"""Recall plan, Phase 2 step 2: how much Active-fire evidence does thermal ALONE carry? (thermal-only model)

  python ablations/phase2_thermal_check.py                 # 4 epochs, heat representation (~25 min incl. evaluation)
  python ablations/phase2_thermal_check.py --repr color    # the same with the original colour-palette thermal

Trains a thermal-only MiT-B0 (model.name = thermal) on the aligned thermal image (A2 alignment: pooled XoFTR with
manual fallback), with the Phase 2 heat representation and gain/offset augmentation, then scores it on clean
validation and test. Stop rule (RECALL_PLAN.md): if validation Active AP < 0.12 and recall at precision >= 0.3 is
below 0.15, thermal cannot raise recall on this data and the fusion work stops. Note: AP is over the whole frame;
22-32% of Active pixels lie outside the thermal view, so the in-view recall is also reported.
Writes <results>/studies/<split>/phase2/THERMAL_CHECK_<repr>.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE / "A2_smoke_aware_fusion"))
import a2_settings as A2
from wildfire import study, studies
from wildfire.common import read_json, run_dir


def scores(cfg, label):
    m = read_json(run_dir(cfg) / "evaluation" / label / "metrics.json")
    pr = read_json(run_dir(cfg) / "evaluation" / label / "active_pr.json")
    p, r = np.array(pr["precision"]), np.array(pr["recall"])
    a = m["full_rgb"]["per_class"]["active"]
    return {"AP": pr["approximate_average_precision"], "recall_at_P03": float(r[p >= 0.3].max()) if (p >= 0.3).any() else 0.0,
            "recall": a["recall"], "precision": a["precision"],
            "recall_in_view": m["supplied_reference_footprint"]["per_class"]["active"]["recall"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="local_config.json")
    ap.add_argument("--split", default="graminoid")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--repr", default="heat", choices=["heat", "color"])
    args = ap.parse_args()
    base = study.load_base(args)
    overrides = {**studies.VANILLA, **A2.ALIGNMENT, "model.name": "thermal", "data.thermal_repr": args.repr}
    if args.repr == "heat":
        overrides["training.thermal_gain_aug"] = 0.5
    cfg = studies.configure(base, overrides, args.split, args.epochs)
    print(f"[phase2] {cfg['run_name']}: thermal-only, {args.repr}, {args.epochs} epochs")
    study.run_experiment(cfg, stage="all")
    val, test = scores(cfg, "val_calibration"), scores(cfg, "test")
    stop = val["AP"] < 0.12 and val["recall_at_P03"] < 0.15
    out = Path(base["output_root"]) / "studies" / args.split / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    L = [f"# Phase 2 thermal-only check ({args.repr}, {args.epochs} epochs)", "", f"Run: `{cfg['run_name']}`", "",
         "| Split | Active AP | Recall at P>=0.3 | Recall (argmax) | Precision | Recall inside thermal view |",
         "|---|---|---|---|---|---|"]
    for name, s in (("validation", val), ("test", test)):
        L.append(f"| {name} | {s['AP']:.3f} | {s['recall_at_P03']:.3f} | {s['recall'] or 0:.3f} | {s['precision'] or 0:.3f} | "
                 f"{s['recall_in_view'] or 0:.3f} |")
    L += ["", f"Stop rule (val AP < 0.12 and recall at P>=0.3 < 0.15): **{'STOP: thermal carries too little fire evidence' if stop else 'CONTINUE to fusion'}**"]
    (out / f"THERMAL_CHECK_{args.repr}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
