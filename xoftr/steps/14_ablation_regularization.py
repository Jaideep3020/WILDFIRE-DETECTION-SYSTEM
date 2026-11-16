"""STEP 14 (ablation D) - training regularisation: thermal dropout off; RGB corruption augmentation off.

  python steps/14_ablation_regularization.py

Varies the best setting so far. Needs: step 13.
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
    with progress.track(base["output_root"], "14_ablation_regularization", split, stage=args.stage) as t:
        state.run_step("regularization", study.REGULARIZATION_VARIANTS, stage=args.stage, save_predictions=args.save_predictions,
                       previous=("preprocessing",), allow_skip=args.allow_skip, tracker=t)


if __name__ == "__main__":
    main()
