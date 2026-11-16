"""STEP 6 - calibrate thresholds on validation, then score the held-out test site for ONE trained model.

  python steps/06_evaluate.py --split graminoid --model cmx_gated --backbone mit_b0 --registration provided
  python steps/06_evaluate.py ... --save-predictions     # also save masks, colour masks, overlays, region files

Use the same model options as in step 5. Needs the trained run from step 5.
Saved: <results>/<run_name>/alarm_thresholds.json and evaluation/test/{metrics.json,per_image.csv,
confusion_matrix.csv/png,active_pr.json,smoldering_pr.json} (+ predictions/<image>/ with --save-predictions);
<results>/ablation_summary.csv is rebuilt from all evaluated runs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _experiment_args
from wildfire import progress, study


def extra(parser):
    parser.add_argument("--save-predictions", action="store_true", help="save masks and overlays for every test image")


def main():
    args, base, splits, overrides = _experiment_args.build(__doc__, extra=extra)
    for split in splits:
        cfg = study.configure(base, overrides, split)
        with progress.track(base["output_root"], "06_evaluate", split, run=cfg["run_name"]) as t:
            score = study.run_experiment(cfg, stage="evaluate", save_predictions=args.save_predictions)
            metrics = Path(cfg["output_root"]) / cfg["run_name"] / "evaluation" / "test" / "metrics.json"
            t.item(cfg["run_name"], "done" if metrics.exists() else "failed", metrics)
            print(f"Scores: {metrics}")


if __name__ == "__main__":
    main()
