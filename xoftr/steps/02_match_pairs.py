"""STEP 2 - XoFTR matching pairs for EVERY image, plus the basic per-pair alignment.

  python steps/02_match_pairs.py --split both                       # pretrained XoFTR
  python steps/02_match_pairs.py --split both --weights finetuned   # after step 3

Needs: step 1 (local data) and weights/weights_xoftr_640.ckpt.
Saved to <results>/ :
  match_cache/                       raw matches (survive a Colab reset)
  matching_pairs/<signature>/<image>/  matches.npz, matches.csv, matches.jpg, registration.json
  preprocessed/<signature>/<image>/    aligned thermal, valid mask, CLAHE version, alignment overlay
  progress/02_match_pairs__<split>.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import progress, study
from wildfire.registration import registration_summary


def main():
    parser = study.common_parser(__doc__, default_split="both")
    parser.add_argument("--weights", choices=["pretrained", "finetuned"], default="pretrained")
    args = parser.parse_args()
    base = study.load_base(args)
    if not study.xoftr_available():
        raise SystemExit("weights/weights_xoftr_640.ckpt is missing. Copy it into xoftr/weights/ first.")
    for split in study.split_list(args.split):
        cfg = study.configure(base, {"registration.method": "xoftr", "registration.weights": args.weights}, split)
        with progress.track(base["output_root"], "02_match_pairs", split, weights=args.weights) as t:
            if args.weights == "finetuned" and not Path(cfg["registration"]["checkpoint"]).is_file():
                raise SystemExit(f"Fine-tuned checkpoint missing: {cfg['registration']['checkpoint']}\n"
                                 f"Run first: python steps/03_finetune_xoftr.py --split {split}")
            summary = registration_summary(study.prepare(cfg))
            t.item("matching", "done", summary)
            print(summary)


if __name__ == "__main__":
    main()
