"""STEP 10 - baseline: RGB-only, MiT-B0 encoder. Every later run is compared with it.

  python steps/10_baseline.py                       # train + evaluate on graminoid
  python steps/10_baseline.py --stage train         # train only; evaluate later with --stage evaluate

Needs: step 1; step 2/04 are not needed (RGB-only uses no alignment).
Saved: <results>/graminoid_rgb_provided_b0_color/ (history.csv, best.pt, evaluation/test/metrics.json),
ablation_state.json (the carry-forward record), progress/10_baseline__<split>.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import progress, study


def main():
    parser = study.common_parser(__doc__, split_help="held-out split used to CHOOSE settings (use the same one in every ablation step)")
    parser.add_argument("--stage", choices=["train", "evaluate", "all"], default="all",
                        help="train: train variants and pick the winner by validation mIoU; evaluate: score them on the test site; all: both")
    parser.add_argument("--save-predictions", action="store_true", help="save masks/overlays for every variant (large)")
    parser.add_argument("--allow-skip", action="store_true", help="continue even if an earlier ablation step was not run")
    args = parser.parse_args()
    base = study.load_base(args)
    split = study.split_list(args.split)[0]
    state = study.State(base, split)
    with progress.track(base["output_root"], "10_baseline", split, stage=args.stage) as t:
        candidate = state.consider(study.BASELINE, stage=args.stage, save_predictions=args.save_predictions)
        if args.stage in ("train", "all") and candidate["val_mIoU"] is not None:
            state.data["steps"]["baseline"] = {"trained": True, "candidates": [candidate], "winner": candidate["run_name"]}
        state.save()
        t.item(candidate["run_name"], "done" if candidate["val_mIoU"] is not None else "failed", f"val mIoU {candidate['val_mIoU']}")


if __name__ == "__main__":
    main()
