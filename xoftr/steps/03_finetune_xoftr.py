"""STEP 3 - fine-tune XoFTR on HotSight's training split.

  python steps/03_finetune_xoftr.py --split both

Starts from the pretrained checkpoint. Ground-truth correspondences come from the dataset's homography
plus random known warps of the thermal image. The checkpoint with the best agreement with the supplied
homography on VALIDATION pairs is kept; epoch 0 is the pretrained model, so the result is never worse
than pretrained on that measure. One checkpoint per held-out split (the test site is never used).
Resumes after an interruption from the last finished epoch.

Needs: step 1 and weights/weights_xoftr_640.ckpt (step 2 is not required).
Saved: <results>/xoftr_finetune_<split>/{best.ckpt,last.ckpt,history.csv,done.json}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import progress, study
from wildfire.dataset import load_manifest
from wildfire.xoftr_finetune import finetune, finetune_dir


def main():
    parser = study.common_parser(__doc__, default_split="both")
    parser.add_argument("--epochs", type=int, default=None, help="override xoftr_finetune.epochs from the config")
    args = parser.parse_args()
    base = study.load_base(args)
    if args.epochs:
        base["xoftr_finetune"]["epochs"] = args.epochs
    if not study.xoftr_available():
        raise SystemExit("weights/weights_xoftr_640.ckpt is missing. Copy it into xoftr/weights/ first.")
    for split in study.split_list(args.split):
        cfg = study.configure(base, {"registration.method": "xoftr"}, split)
        study.ensure_manifest(cfg)
        with progress.track(base["output_root"], "03_finetune_xoftr", split,
                            epochs=base["xoftr_finetune"]["epochs"]) as t:
            checkpoint = finetune(cfg, load_manifest(cfg))
            t.item("finetune", "done", checkpoint)
            print(f"History: {finetune_dir(cfg) / 'history.csv'}")


if __name__ == "__main__":
    main()
