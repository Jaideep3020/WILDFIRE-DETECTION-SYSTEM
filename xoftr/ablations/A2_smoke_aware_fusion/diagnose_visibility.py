"""A2 step F0 / F4 - does the visibility head find the smoke? (no training)

  python ablations/A2_smoke_aware_fusion/diagnose_visibility.py --run <run folder or best.pt>
  python ablations/A2_smoke_aware_fusion/diagnose_visibility.py --run <...> --images 60 --severity 0.8

Loads a cmx_vis checkpoint and scores its visibility head on VALIDATION images under several smokes:
  none         no smoke added (the head should predict ~0)
  train_<kind> each training smoke generator in the checkpoint's config (training.smoke_kinds, default plume), at --severity
  test_<level> the TEST smoke generator (dataset.smoke_opacity; never used in training) at 0.5 and at --severity
and, as references, the haze cue alone (raw dark channel, best threshold) and "smoke everywhere" (the IoU of a head
that predicts smoke on every pixel = the share of pixels with smoke; at level 0.8 the test smoke covers ~90%).

Reading the result:
  fails on train_* too           -> the head UNDERFITS (capacity / loss), not a generalisation problem
  fine on train_*, fails on test -> it does not GENERALISE to unseen smoke (training smoke too narrow)
  haze cue alone beats the head  -> the head is not even using its strongest input

Pass rule (F4 gate before a full run), all of:
  - on both test levels: IoU@0.3 >= 0.3 and MAE < 0.25 (finds the unseen smoke, at about the right density);
  - on test level 0.5 (partial coverage): mean prediction inside the smoke exceeds that outside it by >= 0.15
    (it says WHERE the smoke is; a constant "smoke everywhere" head passes the IoU/MAE rule at level 0.8 alone);
  - with no smoke: mean prediction < 0.15 (it does not report smoke on clear images, which would push every gate
    toward thermal).
Writes <run>/diagnose_visibility/VISIBILITY.md and visibility.json.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from wildfire import study
from wildfire.common import write_json
from wildfire.dataset import corrupt_rgb, dark_channel, load_cached, smoke_opacity, training_smoke

PASS_IOU, PASS_MAE, CUT = 0.3, 0.25, 0.3
PASS_SEPARATION, PASS_CLEAN = 0.15, 0.15
PARTIAL_LEVEL = 0.5   # test smoke level with partial coverage, for the "where" check


def score(pred, true, mask):
    """MAE, IoU at CUT, mean predicted inside / outside the true smoke, on the masked pixels."""
    p, t = pred[mask], true[mask]
    smoky = t > CUT
    return {"mae": float(np.abs(p - t).mean()) if p.size else 0.0,
            "inter": int(((p > CUT) & smoky).sum()), "union": int(((p > CUT) | smoky).sum()),
            "smoky": int(smoky.sum()), "pixels": int(smoky.size),
            "pred_in": float(p[smoky].mean()) if smoky.any() else None,
            "pred_out": float(p[~smoky].mean()) if (~smoky).any() else None,
            "true_mean": float(t.mean()) if t.size else 0.0, "pred_mean": float(p.mean()) if p.size else 0.0}


def combine(rows):
    union = sum(r["union"] for r in rows)
    pixels = sum(r["pixels"] for r in rows)
    out = {"frames": len(rows), "mae": float(np.mean([r["mae"] for r in rows])),
           "iou": sum(r["inter"] for r in rows) / union if union else None,
           "iou_smoke_everywhere": sum(r["smoky"] for r in rows) / pixels if pixels else None,
           "true_mean": float(np.mean([r["true_mean"] for r in rows])),
           "pred_mean": float(np.mean([r["pred_mean"] for r in rows]))}
    for key in ("pred_in", "pred_out"):
        vals = [r[key] for r in rows if r[key] is not None]
        out[key] = float(np.mean(vals)) if vals else None
    return out


def diagnose(checkpoint, images=40, severity=0.8, seed=0, device=None):
    """Score the visibility head of `checkpoint` (a cmx_vis run folder or best.pt). Returns (result, markdown lines)."""
    import torch
    from wildfire.inference import predict_tiled
    from wildfire.model import WildfireCMX
    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    if cfg["model"]["name"] != "cmx_vis":
        raise SystemExit(f"{checkpoint}: model {cfg['model']['name']} has no visibility head")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WildfireCMX(cfg, initialize_pretrained=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    records = sorted([r for r in study.prepare(cfg) if r["split"] == "val"], key=lambda r: r["id"])
    random.Random(seed).shuffle(records)
    records = records[:images]
    kinds = list(cfg["training"].get("smoke_kinds", ["plume"]))
    levels = sorted({PARTIAL_LEVEL, float(severity)})
    tests = {f"test_{level:g}": level for level in levels}
    main_test = f"test_{float(severity):g}"
    conditions = ["none"] + [f"train_{k}" for k in kinds] + list(tests)
    rows = {c: [] for c in conditions}
    haze_rows = {t: [] for t in (0.3, 0.4, 0.5, 0.6)}
    ignore_dark = cfg["training"].get("visibility_ignore_dark", 0.6)
    for i, record in enumerate(records):
        d = load_cached(record)
        clean = d["rgb"]
        # Score only pixels without probable REAL smoke ('unknown' label, or a high raw dark channel): their true
        # opacity is unknown, so 0 would be a wrong reference there (same rule as the training mask).
        mask = (d["label"] != 4) & (d["label"] != 255)
        if ignore_dark is not None:
            mask &= dark_channel(clean) <= ignore_dark
        for condition in conditions:
            if condition == "none":
                smoky, true = clean, np.zeros(clean.shape[:2], np.float32)
            elif condition in tests:
                true = smoke_opacity(clean, tests[condition])
                smoky = corrupt_rgb(clean, "smoke", tests[condition])
            else:
                np.random.seed(seed * 1000 + i)   # the same smoke for every checkpoint
                smoky, true = training_smoke(clean, severity, condition[len("train_"):])
            _, pred = predict_tiled(model, dict(d, rgb=smoky), cfg, device, with_opacity=True)
            rows[condition].append(score(pred, true, mask))
            if condition == main_test:
                haze = dark_channel(smoky)
                for t in haze_rows:   # the haze cue alone as a predictor: smoke where the dark channel exceeds t
                    haze_rows[t].append(score((haze > t).astype(np.float32), true, mask))
    result = {c: combine(r) for c, r in rows.items()}
    haze = {t: combine(r) for t, r in haze_rows.items()}
    best_t = max(haze, key=lambda t: haze[t]["iou"] or 0)
    result[f"haze_cue_only_{main_test}"] = dict(haze[best_t], threshold=best_t)

    def separation(r):
        return None if r["pred_in"] is None or r["pred_out"] is None else r["pred_in"] - r["pred_out"]
    partial = result[f"test_{PARTIAL_LEVEL:g}"]
    rules = {
        **{f"{name}: IoU@{CUT} >= {PASS_IOU}": (result[name]["iou"] or 0) >= PASS_IOU for name in tests},
        **{f"{name}: MAE < {PASS_MAE}": result[name]["mae"] < PASS_MAE for name in tests},
        f"test_{PARTIAL_LEVEL:g}: inside - outside >= {PASS_SEPARATION}": (separation(partial) or 0) >= PASS_SEPARATION,
        f"none: mean prediction < {PASS_CLEAN}": result["none"]["pred_mean"] < PASS_CLEAN,
    }
    passed = all(rules.values())
    train_ok = all((result[f"train_{k}"]["iou"] or 0) >= PASS_IOU for k in kinds)
    verdict = ("PASS" if passed else
               "FALSE ALARMS (predicts smoke on clear images)" if not rules[f"none: mean prediction < {PASS_CLEAN}"] else
               "UNDERFITS (fails on its own training smoke)" if not train_ok else
               "DOES NOT GENERALISE (fails on the unseen test smoke)")

    def f(v):
        return "n/a" if v is None else f"{v:.3f}"
    L = [f"# Visibility head check: {checkpoint.parent.name} ({checkpoint.name})", "",
         f"Validation, {len(records)} images; training smokes at level {severity}, test smoke at levels "
         f"{', '.join(f'{x:g}' for x in levels)}. Pixels with probable real smoke are excluded.", "",
         f"**{verdict}**", "", "| Pass rule | Met |", "|---|---|"]
    L += [f"| {rule} | {'yes' if ok else '**no**'} |" for rule, ok in rules.items()]
    L += ["", "| Smoke | MAE | IoU@0.3 | IoU of 'smoke everywhere' | Mean true opacity | Mean predicted | "
          "Predicted inside smoke | Predicted outside | Inside - outside |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in result.items():
        label = name if not name.startswith("haze_cue_only") else \
            f"haze cue only, {main_test} (dark channel > {r['threshold']})"
        L.append(f"| {label} | {f(r['mae'])} | {f(r['iou'])} | {f(r['iou_smoke_everywhere'])} | {f(r['true_mean'])} | "
                 f"{f(r['pred_mean'])} | {f(r['pred_in'])} | {f(r['pred_out'])} | {f(separation(r))} |")
    return {"checkpoint": str(checkpoint), "severity": severity, "images": len(records), "verdict": verdict,
            "pass": passed, "rules": rules, "conditions": result}, L


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder (with best.pt) or a checkpoint file")
    parser.add_argument("--images", type=int, default=40)
    parser.add_argument("--severity", type=float, default=0.8)
    args = parser.parse_args()
    result, L = diagnose(args.run, args.images, args.severity)
    out = Path(result["checkpoint"]).parent / "diagnose_visibility"
    out.mkdir(parents=True, exist_ok=True)
    (out / "VISIBILITY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    write_json(out / "visibility.json", result)
    print("\n".join(L))
    print(f"\nWritten: {out / 'VISIBILITY.md'}")
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
