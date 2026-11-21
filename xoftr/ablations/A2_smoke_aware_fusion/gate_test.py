"""A2 step F5 - gate test: does the thermal branch of a trained cmx_vis model carry Active-fire evidence? (no training)

  python ablations/A2_smoke_aware_fusion/gate_test.py --run <cmx_vis run folder>                 # validation only (~10 min)
  python ablations/A2_smoke_aware_fusion/gate_test.py --run <...> --test                          # + test (~75 min)

Re-scores the trained checkpoint (best.pt) with its per-pixel thermal gates forced, with the same evaluation code
(wildfire.evaluate.evaluate), on clean images and under the test smoke at level 0.8:
  learned        gates as trained (reproduces the normal evaluation: a check that this harness changes nothing else)
  rgb_only       gate = 0 everywhere: thermal ignored, the decoder sees the model's own RGB stream only
  full_fusion    gate = alignment trust (the learned factor forced to 1): thermal used wherever it is aligned
  believe_clear  learned gate, but told the visibility head found no smoke (opacity 0)
  believe_smoke  learned gate, but told the whole image is smoke (opacity 1)
  gray_rgb_*     the RGB image replaced by flat grey (no RGB evidence at all), gate forced to trust (full), 0 (none:
                 the floor, nothing to see) or learned: the Active recall that thermal ALONE supports through this
                 model. gray_rgb_full well above gray_rgb_none -> thermal carries fire evidence; near it -> it does not.
Forced gates put the decoder off its training distribution, so read these as probes of where the evidence is, not as
alternative models. Threshold-free columns (AP, best recall at precision >= 0.3) are given because the calibrated
alarm threshold belongs to the learned gate.

Also measures the learned gates on validation: their mean per encoder stage inside the thermal view, on Active-fire
pixels vs background, and inside vs outside the test smoke (does the gate open where smoke hides RGB?).

Results go to <run>/evaluation/<label>_gatetest_<variant>/ (one folder per condition; existing ones are reused) and
<run>/gate_test/GATE_TEST.md + gate_test.json.
"""
import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from wildfire import study
from wildfire.common import read_json, run_dir, write_json

SEVERITY = 0.8
GRAY = 128
PRECISION_FLOOR = 0.3
# variant -> (gate rule, RGB replaced by grey?)
VARIANTS = {
    "learned": ("learned", False),
    "rgb_only": ("zero", False),
    "full_fusion": ("trust", False),
    "believe_clear": ("opacity0", False),
    "believe_smoke": ("opacity1", False),
    "gray_rgb_full": ("trust", True),
    "gray_rgb_none": ("zero", True),
    "gray_rgb_learned": ("learned", True),
}
GRAY_VARIANTS = [v for v, (_, gray) in VARIANTS.items() if gray]
# (split, corruption) -> variants. Grey-RGB variants ignore the RGB corruption, so they run on clean images only.
PLAN_VAL = {("val", "none"): list(VARIANTS), ("val", "smoke"): [v for v in VARIANTS if v not in GRAY_VARIANTS]}
PLAN_TEST = {("test", "none"): ["rgb_only", "full_fusion", "believe_clear", "gray_rgb_full", "gray_rgb_none"],
             ("test", "smoke"): ["rgb_only", "full_fusion", "believe_clear", "believe_smoke"]}


@contextlib.contextmanager
def forced(rule, gray, record=None):
    """Patch VisibilityGate.forward (gate rule) and evaluate's corrupt_rgb (grey RGB) for the duration.
    record: a list that receives every gate output (for gate_stats)."""
    import torch
    from wildfire import evaluate as E
    from wildfire import model as M
    original_gate, original_corrupt = M.VisibilityGate.forward, E.corrupt_rgb

    def gate(self, rgb, ir, opacity, trust):
        if rule == "zero":
            out = torch.zeros_like(trust)
        elif rule == "trust":
            out = trust
        elif rule == "opacity0":
            out = original_gate(self, rgb, ir, torch.zeros_like(opacity), trust)
        elif rule == "opacity1":
            out = original_gate(self, rgb, ir, torch.ones_like(opacity), trust)
        else:
            out = original_gate(self, rgb, ir, opacity, trust)
        if record is not None:
            record.append(out.detach().float().cpu())
        return out

    def grey(image, kind, severity):
        return np.full_like(image, GRAY)

    M.VisibilityGate.forward = gate
    if gray:
        E.corrupt_rgb = grey
    try:
        yield
    finally:
        M.VisibilityGate.forward, E.corrupt_rgb = original_gate, original_corrupt


def label_of(split, corruption, variant):
    base = split if corruption == "none" else f"{split}_{corruption}_{SEVERITY:g}"
    return base + ("" if variant is None else f"_gatetest_{variant}")


def best_recall_at_precision(curve, floor=PRECISION_FLOOR):
    p, r = np.array(curve["precision"], float), np.array(curve["recall"], float)
    ok = p >= floor
    return float(r[ok].max()) if ok.any() else 0.0


def read_condition(folder):
    m = read_json(folder / "metrics.json")
    curve = read_json(folder / "active_pr.json")
    active, foot = m["full_rgb"]["per_class"]["active"], m["supplied_reference_footprint"]["per_class"]["active"]
    outside = m["outside_reference_footprint"]["per_class"]["active"]
    return {"recall": active["recall"], "precision": active["precision"], "IoU": active["IoU"],
            "recall_in_thermal_view": foot["recall"], "recall_outside_thermal_view": outside["recall"],
            "frame_recall": m["frame_detection"]["active"]["recall"],
            "recall_at_alarm_threshold": m["operating_point"]["active"]["recall"],
            "AP": curve["approximate_average_precision"],
            "best_recall_at_precision_0.3": best_recall_at_precision(curve), "mIoU": m["full_rgb"]["mIoU"]}


def run_plan(cfg, records, checkpoint, plan, fresh=False):
    from wildfire.evaluate import evaluate
    results = {}
    for (split, corruption), variants in plan.items():
        for variant in variants:
            label = label_of(split, corruption, variant)
            folder = run_dir(cfg) / "evaluation" / label
            if fresh or not (folder / "metrics.json").exists():
                rule, gray = VARIANTS[variant]
                with forced(rule, gray):
                    evaluate(cfg, records, checkpoint, split=split, corruption=corruption,
                             severity=SEVERITY if corruption != "none" else 0.0,
                             output_suffix=f"_gatetest_{variant}", save_outputs=False)
            results[label] = dict(read_condition(folder), split=split, corruption=corruption, variant=variant)
    return results


def gate_stats(cfg, records, checkpoint, corruption, severity):
    """Learned gates on validation: mean per stage over the thermal view, on Active / background pixels, and
    inside / outside the true test smoke (opacity > 0.3)."""
    import torch
    import torch.nn.functional as F
    from wildfire.dataset import corrupt_rgb, load_cached, smoke_opacity
    from wildfire.inference import predict_tiled, tile_starts
    from wildfire.model import WildfireCMX
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = WildfireCMX(state["config"], initialize_pretrained=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    tile, stride = cfg["data"]["crop_size"], cfg["data"]["stride"]
    regions = ("view", "active", "background", "smoke", "clear")
    sums = {r: np.zeros(4) for r in regions}
    counts = {r: 0 for r in regions}
    opacity_sum = {r: 0.0 for r in regions}
    for record in [r for r in records if r["split"] == "val"]:
        d = load_cached(record)
        true = smoke_opacity(d["rgb"], severity) if corruption != "none" else np.zeros(d["rgb"].shape[:2], np.float32)
        d["rgb"] = corrupt_rgb(d["rgb"], corruption, severity)
        gates = []
        with forced("learned", False, record=gates):
            _, opacity = predict_tiled(model, d, cfg, device, with_opacity=True)
        h, w = d["rgb"].shape[:2]
        H, W = max(h, tile), max(w, tile)
        stitched, count = np.zeros((4, H, W), np.float32), np.zeros((H, W), np.float32)
        k = 0
        for y in tile_starts(H, tile, stride):
            for x in tile_starts(W, tile, stride):
                for s in range(4):
                    g = F.interpolate(gates[k + s], size=(tile, tile), mode="bilinear", align_corners=False)
                    stitched[s, y:y+tile, x:x+tile] += g[0, 0].numpy()
                count[y:y+tile, x:x+tile] += 1
                k += 4
        if k != len(gates):
            raise RuntimeError(f"Gate count {len(gates)} does not match the tiling ({k})")
        stitched = (stitched / count[None])[:, :h, :w]
        view = d["valid"] > 0
        masks = {"view": view, "active": view & (d["label"] == 0), "background": view & (d["label"] == 3)}
        if corruption != "none":
            masks.update(smoke=view & (true > 0.3), clear=view & (true <= 0.3))
        for r, m in masks.items():
            n = int(m.sum())
            if n:
                sums[r] += stitched[:, m].sum(1)
                counts[r] += n
                opacity_sum[r] += float(opacity[m].sum())
    return {r: {"pixels": counts[r], "gate_per_stage": (sums[r] / counts[r]).tolist(),
                "predicted_opacity": opacity_sum[r] / counts[r]} for r in regions if counts[r]}


def report(run, results, existing, stats):
    def f(v):
        return "n/a" if v is None else f"{v:.3f}"
    cols = ["recall", "precision", "best_recall_at_precision_0.3", "AP", "recall_in_thermal_view",
            "recall_outside_thermal_view", "frame_recall", "recall_at_alarm_threshold"]
    head = ["Active recall", "precision", "best recall at P>=0.3", "AP", "recall in thermal view",
            "recall outside thermal view", "frame recall", "recall at alarm threshold"]
    L = [f"# Gate test: {run.name}", "",
         "Same checkpoint (best.pt), thermal gates forced at test time, no retraining. Smoke = the test smoke "
         f"generator at level {SEVERITY:g}. Grey RGB = the RGB image replaced by flat grey (only thermal can show fire).",
         "",
         "- 'Frame recall' and 'recall at alarm threshold' use the run's calibrated alarm threshold on BOTH splits "
         "(the same for every variant). The A2 table's validation columns use 0.5, so compare those two columns "
         "between variants here, not with the A2 table. Argmax recall, AP and best recall at P>=0.3 do not depend "
         "on the threshold.",
         "- 'Recall in / outside thermal view' use the supplied-homography footprint (as in the A2 table); thermal "
         "can only help inside it, so for the grey-RGB rows read the 'in thermal view' column. The gate tables below "
         "use the aligned thermal valid mask instead.",
         "- Grey RGB has a dark channel of 0.5 everywhere, which the visibility head reads as dense smoke, so "
         "gray_rgb_learned is the learned gate believing the whole frame is smoke.",
         ""]
    for split in ("val", "test"):
        rows = {k: v for k, v in results.items() if v["split"] == split}
        if not rows:
            continue
        L += [f"## {'Validation' if split == 'val' else 'Test (Graminoid)'}", "",
              "| Condition | Gate | " + " | ".join(head) + " |", "|---" * (len(head) + 2) + "|"]
        for corruption in ("none", "smoke"):
            for label, r in rows.items():
                if r["corruption"] == corruption:
                    L.append(f"| {'clean' if corruption == 'none' else f'smoke {SEVERITY:g}'} | {r['variant']} | "
                             + " | ".join(f(r[c]) for c in cols) + " |")
        L.append("")
    if existing:
        L += ["Normal evaluation of the same checkpoint (reference for 'learned'): "
              + "; ".join(f"`{k}` recall {f(v['recall'])}, AP {f(v['AP'])}" for k, v in existing.items()), ""]
    for condition, s in stats.items():
        L += [f"## Learned gates on validation, {condition}", "",
              "| Pixels (inside the thermal view) | Count | Gate stage 1 | stage 2 | stage 3 | stage 4 | "
              "Predicted smoke opacity |", "|---|---|---|---|---|---|---|"]
        for region, v in s.items():
            L.append(f"| {region} | {v['pixels']} | " + " | ".join(f(g) for g in v["gate_per_stage"])
                     + f" | {f(v['predicted_opacity'])} |")
        L.append("")
    return L


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="cmx_vis run folder (with best.pt and config.json)")
    parser.add_argument("--test", action="store_true", help="also score the test site (~75 min)")
    parser.add_argument("--fresh", action="store_true", help="re-score conditions that already have results")
    args = parser.parse_args()
    run = Path(args.run)
    cfg = read_json(run / "config.json")
    if cfg["model"]["name"] != "cmx_vis":
        raise SystemExit(f"{run}: model {cfg['model']['name']} has no visibility gates")
    if run_dir(cfg).resolve() != run.resolve():
        raise SystemExit(f"{run} is not where its config puts it ({run_dir(cfg)}); check output_root")
    checkpoint = run / "best.pt"
    records = study.prepare(cfg)
    plan = {**PLAN_VAL, **(PLAN_TEST if args.test else {})}
    results = run_plan(cfg, records, checkpoint, plan, args.fresh)
    existing = {}
    for label in ("val_smoke_0.8", "test", "test_smoke_0.8"):
        if (run / "evaluation" / label / "metrics.json").exists():
            existing[label] = read_condition(run / "evaluation" / label)
    learned = results.get(label_of("val", "smoke", "learned"))
    if learned and "val_smoke_0.8" in existing and abs(learned["recall"] - existing["val_smoke_0.8"]["recall"]) > 1e-6:
        raise SystemExit("The 'learned' variant does not reproduce the normal evaluation; the harness changed "
                         f"something else ({learned['recall']} vs {existing['val_smoke_0.8']['recall']})")
    stats = {"clean": gate_stats(cfg, records, checkpoint, "none", 0.0),
             f"smoke {SEVERITY:g}": gate_stats(cfg, records, checkpoint, "smoke", SEVERITY)}
    L = report(run, results, existing, stats)
    out = run / "gate_test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "GATE_TEST.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    write_json(out / "gate_test.json", {"results": results, "normal_evaluation": existing, "gate_stats": stats})
    print("\n".join(L))
    print(f"Written: {out / 'GATE_TEST.md'}")


if __name__ == "__main__":
    main()
