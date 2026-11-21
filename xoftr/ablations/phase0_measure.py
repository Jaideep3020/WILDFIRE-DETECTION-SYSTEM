"""Recall plan, Phase 0: measure Active-fire recall properly on existing checkpoints (no training).

  python ablations/phase0_measure.py --run <run folder> [--run <run folder> ...]
  python ablations/phase0_measure.py --run <...> --limit 6            # quick check on a few images per split

For each checkpoint (best.pt), on validation and test (clean images), with these inference variants:
  base          the normal inference (1x scale)
  s0.75 / s0.5  the image downscaled to 0.75x / 0.5x before inference, probabilities scaled back
                (the test site was flown at 61 m vs 30-35 m: fire looks about half as large; does 0.5x help?)
  flip          mean of 1x and its horizontal flip
  tta           mean of 0.5x, 0.75x, 1x and their flips
it reports:
  - Active recall / precision / IoU at argmax (the current headline number) and AP;
  - recall / precision at an alarm threshold chosen on VALIDATION (highest recall with precision >= 0.3, the same
    rule as the pipeline's calibration), per variant;
  - logit adjustment: argmax of log p - tau * log(training class prior), tau chosen on validation (highest Active
    recall with Active precision >= 0.5), all tau values listed for reference;
  - where true-Active pixels go (Active / Smoldering / Warm / Background / Unknown);
  - "fire" recall: Active + Smoldering merged (truth and prediction), and lenient recall (true Active predicted as
    Active, Smoldering or Warm);
  - frame recall and fire-region (connected component) recall at the alarm threshold: a region counts as found when
    >= 50% of its pixels are raised, or (lenient) when any raised region of >= 4 px touches it;
  - per-clip recall at argmax and at the threshold, and recall without Graminoid-10.
Nothing is tuned on the test site: thresholds and tau come from validation.

Scored on the cached working grid (half resolution, labels resized nearest-neighbour; the official evaluation scores
the full-resolution mask, the difference is < 0.01). Writes <results>/phase0/<run>/phase0.json, PHASE0.md, and
truth | argmax | alarm maps for the Graminoid-10 and Graminoid-12 frames (phase0/<run>/maps/).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import CLASSES, COLORS, study
from wildfire.common import read_json, write_json
from wildfire.evaluate import choose_threshold
from wildfire.metrics import BinaryPR, confusion_matrix

SCALES = (1.0, 0.75, 0.5)
VARIANTS = ("base", "s0.75", "s0.5", "flip", "tta")
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_PRECISION = 0.3        # alarm threshold rule (as calibration_min_precision)
TAU_MIN_PRECISION = 0.5    # logit adjustment: highest recall with precision >= this on validation
MIN_REGION_PX = 4          # alarm_min_pixels 16 at full resolution = 4 on the half-resolution working grid
MAP_CLIPS = ("Graminoid-10", "Graminoid-12")
ACTIVE = 0


def predict(model, d, cfg, device, scale, flip):
    from wildfire.inference import predict_tiled
    rgb, ir, valid = d["rgb"], d["ir"], d["valid"]
    h, w = rgb.shape[:2]
    if flip:
        rgb, ir, valid = rgb[:, ::-1].copy(), ir[:, ::-1].copy(), valid[:, ::-1].copy()
    if scale != 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        ir = cv2.resize(ir, size, interpolation=cv2.INTER_AREA)
        valid = cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST)
    p = predict_tiled(model, dict(d, rgb=rgb, ir=ir, valid=valid), cfg, device)
    if scale != 1.0:
        p = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in p])
        p /= np.maximum(p.sum(0, keepdims=True), 1e-8)
    return p[:, :, ::-1].copy() if flip else p


def variant_probs(model, d, cfg, device):
    raw = {(s, f): predict(model, d, cfg, device, s, f) for s in SCALES for f in (False, True)}
    return {"base": raw[(1.0, False)], "s0.75": raw[(0.75, False)], "s0.5": raw[(0.5, False)],
            "flip": (raw[(1.0, False)] + raw[(1.0, True)]) / 2,
            "tta": sum(raw.values()) / len(raw)}


class Stats:
    """Accumulators for one (split, variant). Threshold-dependent parts need a threshold (test pass only)."""

    def __init__(self):
        self.cm = np.zeros((5, 5), np.int64)
        self.pr = BinaryPR()
        self.tau_cm = {t: np.zeros((5, 5), np.int64) for t in TAUS}
        self.clip = {}                         # clip -> [active pixels, argmax TP, threshold TP]
        self.thr = np.zeros(3, np.int64)       # TP, FP, FN at the alarm threshold
        self.frames = np.zeros(2, np.int64)    # frames with Active, of which with a raised region
        self.regions = np.zeros(3, np.int64)   # regions, found (>= 50% raised), found (touched by a raised region)

    def update(self, p, label, log_prior, threshold, clip):
        pred = p.argmax(0)
        self.cm += confusion_matrix(label, pred)
        scored = label < 5
        truth = label == ACTIVE
        self.pr.update(p[ACTIVE][scored], truth[scored])
        logp = np.log(np.maximum(p, 1e-8))
        for t in TAUS:
            self.tau_cm[t] += confusion_matrix(label, (logp - t * log_prior[:, None, None]).argmax(0))
        c = self.clip.setdefault(clip, np.zeros(3, np.int64))
        c[0] += int(truth.sum())
        c[1] += int((truth & (pred == ACTIVE)).sum())
        if threshold is None:
            return
        raised = p[ACTIVE] >= threshold
        c[2] += int((truth & raised).sum())
        self.thr += [int((truth & raised).sum()), int((~truth & raised & scored).sum()), int((truth & ~raised).sum())]
        n_raised, raised_lab, stats, _ = cv2.connectedComponentsWithStats(raised.astype(np.uint8), connectivity=8)
        big = np.zeros(n_raised, bool)
        big[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_REGION_PX
        raised_big = big[raised_lab]
        if truth.any():
            self.frames += [1, int(raised_big.any())]
            n, lab = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                region = lab == i
                self.regions += [1, int(raised[region].mean() >= 0.5), int(raised_big[region].any())]


def summary(cm):
    tp = cm[ACTIVE, ACTIVE]
    row, col = cm[ACTIVE].sum(), cm[:, ACTIVE].sum()
    fire_truth, fire_pred, fire_tp = cm[:2].sum(), cm[:, :2].sum(), cm[:2, :2].sum()
    ious = [cm[k, k] / (cm[k].sum() + cm[:, k].sum() - cm[k, k]) for k in range(5)
            if cm[k].sum() + cm[:, k].sum()]
    return {"recall": tp / row if row else None, "precision": tp / col if col else None,
            "IoU": tp / (row + col - tp) if row + col - tp else None,
            "active_to": {CLASSES[j]: cm[ACTIVE, j] / row if row else None for j in range(5)},
            "lenient_recall_A_S_W": cm[ACTIVE, :3].sum() / row if row else None,
            "fire_recall_A+S": fire_tp / fire_truth if fire_truth else None,
            "fire_precision_A+S": fire_tp / fire_pred if fire_pred else None,
            "mIoU": float(np.mean(ious)) if ious else None}


def to_builtin(x):
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_map(out, record, label, p, threshold):
    """truth | argmax | alarm (Active at the threshold), at quarter resolution."""
    out.mkdir(parents=True, exist_ok=True)
    colours = np.asarray(COLORS, np.uint8)
    truth = colours[np.where(label < 5, label, 4)]
    pred = colours[p.argmax(0)]
    alarm = np.zeros_like(truth)
    alarm[p[ACTIVE] >= threshold] = colours[ACTIVE]
    panel = cv2.resize(np.concatenate([truth, pred, alarm], 1), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / f"{record['id']}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def measure(run, limit=None):
    import torch
    from wildfire.dataset import load_cached
    from wildfire.model import WildfireCMX
    cfg = read_json(run / "config.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = WildfireCMX(state["config"], initialize_pretrained=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    records = study.prepare(cfg)
    counts = np.sum([r["class_counts"] for r in records if r["split"] == "train"], axis=0).astype(float)
    log_prior = np.log(counts / counts.sum())
    out = Path(cfg["output_root"]) / "phase0" / run.name
    stats, thresholds, images = {}, {}, {}
    for split in ("val", "test"):   # validation first: it fixes the thresholds used on test
        selected = sorted([r for r in records if r["split"] == split], key=lambda r: r["id"])
        if limit:
            selected = selected[::max(1, len(selected) // limit)][:limit]
        images[split] = len(selected)
        stats[split] = {v: Stats() for v in VARIANTS}
        for k, record in enumerate(selected):
            d = load_cached(record)
            probs = variant_probs(model, d, cfg, device)
            for v, p in probs.items():
                stats[split][v].update(p, d["label"], log_prior, thresholds.get(v), record["clip"])
            if split == "test" and record["clip"] in MAP_CLIPS:
                save_map(out / "maps" / record["clip"], record, d["label"], probs["base"], thresholds["base"])
            print(f"\r[{run.name[:44]}] {split} {k + 1}/{len(selected)}", end="", flush=True)
        print()
        if split == "val":
            thresholds = {v: choose_threshold(stats["val"][v].pr.result(), "recall_at_precision", MIN_PRECISION)
                          for v in VARIANTS}
    result = {"run": run.name, "images": images, "thresholds": thresholds}
    for split in ("val", "test"):
        for v in VARIANTS:
            s = stats[split][v]
            curve = s.pr.result()
            prec, rec = np.array(curve["precision"]), np.array(curve["recall"])
            entry = dict(summary(s.cm), AP=curve["approximate_average_precision"],
                         recall_at_P03=float(rec[prec >= 0.3].max()) if (prec >= 0.3).any() else 0.0,
                         recall_at_P05=float(rec[prec >= 0.5].max()) if (prec >= 0.5).any() else 0.0,
                         tau={t: summary(cm) for t, cm in s.tau_cm.items()},
                         clip={c: {"active_pixels": int(n), "recall_argmax": tp / n if n else None,
                                   "recall_threshold": tt / n if n and split == "test" else None}
                               for c, (n, tp, tt) in sorted(s.clip.items())})
            if split == "test":
                tp, fp, fn = s.thr
                rest = [c for name, c in s.clip.items() if name != "Graminoid-10"]
                n_rest = sum(c[0] for c in rest)
                entry.update(threshold=thresholds[v], recall_threshold=tp / (tp + fn) if tp + fn else None,
                             precision_threshold=tp / (tp + fp) if tp + fp else None,
                             frame_recall=s.frames[1] / s.frames[0] if s.frames[0] else None,
                             region_recall_50=s.regions[1] / s.regions[0] if s.regions[0] else None,
                             region_recall_touch=s.regions[2] / s.regions[0] if s.regions[0] else None,
                             regions=int(s.regions[0]),
                             recall_argmax_without_G10=sum(c[1] for c in rest) / n_rest if n_rest else None,
                             recall_threshold_without_G10=sum(c[2] for c in rest) / n_rest if n_rest else None)
            result[f"{split}/{v}"] = entry
    # logit adjustment: tau chosen on validation (base variant)
    ok = [t for t in TAUS if (result["val/base"]["tau"][t]["precision"] or 0) >= TAU_MIN_PRECISION]
    result["tau_chosen"] = max(ok, key=lambda t: result["val/base"]["tau"][t]["recall"] or 0) if ok else 0.0
    result = to_builtin(result)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "phase0.json", result)
    (out / "PHASE0.md").write_text(report(result), encoding="utf-8")
    return result


def report(res):
    def f(x):
        return "n/a" if x is None else f"{x:.3f}"
    L = [f"# Phase 0 measurement: {res['run']}", "",
         f"Images: {res['images']}. Working grid (half resolution). Thresholds and tau chosen on validation; test is "
         "for reporting only.", "", "## Test, Active fire", "",
         "| Variant | Recall (argmax) | Precision (argmax) | AP | Threshold (from val) | Recall at threshold | "
         "Precision at threshold | Recall at P>=0.5 | Frame recall | Region recall (>=50% raised) | "
         "Region recall (touched) | Recall without G-10 (argmax / threshold) |", "|---" * 12 + "|"]
    for v in VARIANTS:
        e = res[f"test/{v}"]
        L.append(f"| {v} | {f(e['recall'])} | {f(e['precision'])} | {f(e['AP'])} | {f(e['threshold'])} | "
                 f"{f(e['recall_threshold'])} | {f(e['precision_threshold'])} | {f(e['recall_at_P05'])} | "
                 f"{f(e['frame_recall'])} | {f(e['region_recall_50'])} | {f(e['region_recall_touch'])} | "
                 f"{f(e['recall_argmax_without_G10'])} / {f(e['recall_threshold_without_G10'])} |")
    L += ["", "## Validation, Active fire", "", "| Variant | Recall (argmax) | Precision | AP | Recall at P>=0.3 |",
          "|---|---|---|---|---|"]
    for v in VARIANTS:
        e = res[f"val/{v}"]
        L.append(f"| {v} | {f(e['recall'])} | {f(e['precision'])} | {f(e['AP'])} | {f(e['recall_at_P03'])} |")
    L += ["", "## Where true-Active pixels go (argmax, base)", "", "| Split | " + " | ".join(CLASSES) +
          " | Lenient recall (A/S/W) | Fire recall A+S | Fire precision A+S | mIoU |", "|---" * 10 + "|"]
    for split in ("val", "test"):
        e = res[f"{split}/base"]
        L.append(f"| {split} | " + " | ".join(f(e["active_to"][c]) for c in CLASSES) +
                 f" | {f(e['lenient_recall_A_S_W'])} | {f(e['fire_recall_A+S'])} | {f(e['fire_precision_A+S'])} | "
                 f"{f(e['mIoU'])} |")
    L += ["", f"## Logit adjustment (base): tau chosen on validation = {res['tau_chosen']}", "",
          "| tau | Val recall | Val precision | Test recall | Test precision | Test mIoU |", "|---|---|---|---|---|---|"]
    for t in TAUS:
        a, b = res["val/base"]["tau"][str(t)], res["test/base"]["tau"][str(t)]
        L.append(f"| {t} | {f(a['recall'])} | {f(a['precision'])} | {f(b['recall'])} | {f(b['precision'])} | "
                 f"{f(b['mIoU'])} |")
    L += ["", "## Test recall per clip (base)", "",
          "| Clip | Share of Active pixels | Recall argmax | Recall at threshold |", "|---|---|---|---|"]
    clips = res["test/base"]["clip"]
    total = sum(c["active_pixels"] for c in clips.values()) or 1
    for name, c in sorted(clips.items(), key=lambda kv: -kv[1]["active_pixels"]):
        L.append(f"| {name} | {c['active_pixels'] / total:.3f} | {f(c['recall_argmax'])} | {f(c['recall_threshold'])} |")
    return "\n".join(L) + "\n"


def clip_misses(run, clips):
    """Where the true-Active pixels of the given test clips go (base inference, argmax and at the validation
    threshold saved by measure()). Writes phase0/<run>/CLIP_MISSES.md and clip_misses.json; needs phase0.json."""
    import torch
    from wildfire.dataset import load_cached
    from wildfire.inference import predict_tiled
    from wildfire.model import WildfireCMX
    cfg = read_json(run / "config.json")
    out = Path(cfg["output_root"]) / "phase0" / run.name
    threshold = read_json(out / "phase0.json")["thresholds"]["base"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = WildfireCMX(state["config"], initialize_pretrained=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    selected = [r for r in study.prepare(cfg) if r["split"] == "test" and r["clip"] in clips]
    cms = {c: np.zeros((5, 5), np.int64) for c in clips}
    raised = {c: np.zeros(2, np.int64) for c in clips}   # true-Active pixels, of which raised at the threshold
    for k, record in enumerate(selected):
        d = load_cached(record)
        p = predict_tiled(model, d, cfg, device)
        cms[record["clip"]] += confusion_matrix(d["label"], p.argmax(0))
        truth = d["label"] == ACTIVE
        raised[record["clip"]] += [int(truth.sum()), int((truth & (p[ACTIVE] >= threshold)).sum())]
        print(f"\r[{run.name[:44]}] {k + 1}/{len(selected)}", end="", flush=True)
    print()
    result = {}
    L = [f"# Where the missed fire goes: {run.name}", "",
         f"Base inference, working grid. Share of each clip's true-Active pixels by predicted class (argmax), and "
         f"recall at the validation threshold {threshold:.3f}.", "",
         "| Clip | Frames | " + " | ".join(CLASSES) + " | Recall at threshold |", "|---" * 8 + "|"]
    for c in clips:
        row = cms[c][ACTIVE]
        share = row / max(row.sum(), 1)
        n, hit = raised[c]
        result[c] = {"frames": sum(r["clip"] == c for r in selected), "active_pixels": int(row.sum()),
                     "active_to": dict(zip(CLASSES, share.round(4).tolist())),
                     "recall_threshold": hit / n if n else None, "confusion": cms[c].tolist()}
        L.append(f"| {c} | {result[c]['frames']} | " + " | ".join(f"{s:.3f}" for s in share) +
                 f" | {result[c]['recall_threshold']:.3f} |")
    write_json(out / "clip_misses.json", result)
    (out / "CLIP_MISSES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="run folder with best.pt and config.json")
    parser.add_argument("--limit", type=int, default=None, help="images per split (quick check)")
    parser.add_argument("--clip-misses", nargs="+", default=None, metavar="CLIP",
                        help="only count where the true-Active pixels of these test clips go (after a full run)")
    args = parser.parse_args()
    for run in args.run:
        if args.clip_misses:
            clip_misses(Path(run), args.clip_misses)
        else:
            print(report(measure(Path(run), args.limit)))


if __name__ == "__main__":
    main()
