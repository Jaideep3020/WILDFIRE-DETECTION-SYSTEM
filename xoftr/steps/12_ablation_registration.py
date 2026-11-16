"""STEP 12 (ablation B) - alignment variant for the best fusion model so far.

  python steps/12_ablation_registration.py
  python steps/12_ablation_registration.py --quick        # only fine-tuned XoFTR with fallback

Variants (the dataset's homography is the reference already in the table):
  xoftr / xoftr_fallback / xoftr_pooled with pretrained weights, the same two with fine-tuned weights,
  and CLAHE applied before matching.
Needs: steps 11 and 3 (fine-tuned checkpoint); variants whose checkpoint is missing are skipped and logged.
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
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    base = study.load_base(args)
    split = study.split_list(args.split)[0]
    state = study.State(base, split)
    if not study.xoftr_available():
        raise SystemExit("weights/weights_xoftr_640.ckpt is missing. Copy it into xoftr/weights/ first.")
    variants = [study.QUICK_REGISTRATION_VARIANT] if args.quick else study.REGISTRATION_ABLATION_VARIANTS
    with progress.track(base["output_root"], "12_ablation_registration", split, stage=args.stage, variants=len(variants)) as t:
        state.run_step("registration", variants, stage=args.stage, save_predictions=args.save_predictions,
                       previous=("fusion",), allow_skip=args.allow_skip, tracker=t)


if __name__ == "__main__":
    main()
