"""STEP 11 (ablation A) - fusion model x encoder, compared with the baseline.

  python steps/11_ablation_fusion.py                                   # 5 fusion models x MiT-B0 and MiT-B2
  python steps/11_ablation_fusion.py --fusion rgb,cmx_gated --backbones mit_b0     # smaller run
  python steps/11_ablation_fusion.py --stage train                     # train all, choose winner; evaluate later

Fusion models: rgb, thermal, early (RGB+thermal+valid mask stacked), cmx (official CMX fusion),
cmx_gated (CMX + validity/reliability gating). Uses the dataset's homography for alignment here;
alignment is varied in step 12. Needs: step 10.
Saved: one run folder per variant, ablation_state.json (winner by validation mIoU), ablation_summary.csv.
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
    parser.add_argument("--fusion", default=",".join(study.FUSION_MODELS))
    parser.add_argument("--backbones", default="mit_b0,mit_b2")
    args = parser.parse_args()
    base = study.load_base(args)
    split = study.split_list(args.split)[0]
    state = study.State(base, split)
    variants = study.fusion_variants([m.strip() for m in args.fusion.split(",") if m.strip()],
                                     [b.strip() for b in args.backbones.split(",") if b.strip()],
                                     base["training"]["batch_size"])
    with progress.track(base["output_root"], "11_ablation_fusion", split, stage=args.stage, variants=len(variants)) as t:
        state.run_step("fusion", variants, stage=args.stage, save_predictions=args.save_predictions,
                       previous=("baseline",), allow_skip=args.allow_skip, tracker=t)


if __name__ == "__main__":
    main()
