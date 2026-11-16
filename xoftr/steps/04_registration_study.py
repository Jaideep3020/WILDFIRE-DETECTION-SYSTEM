"""STEP 4 - compare alignment variants and build their aligned / pre-processed inputs.

  python steps/04_registration_study.py --split both
  python steps/04_registration_study.py --split both --quick     # only the fine-tuned variant

Variants: pretrained, pretrained + pooled homography, pretrained + CLAHE before matching, fine-tuned,
fine-tuned + pooled. For each, XoFTR matches (cached) become a homography, the thermal image is warped
into the RGB frame and a valid mask is built. Writes one quality row per variant.
Needs: step 1 and weights; the fine-tuned variants need step 3 (skipped with a message otherwise).

Saved: <results>/registration_summary.csv (median/90th-percentile disagreement with the supplied
homography, accepted / fallback / rejected counts), matching_pairs/, preprocessed/, progress/04_*.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import progress, study
from wildfire.common import read_json, write_json
from wildfire.registration import registration_summary


def main():
    parser = study.common_parser(__doc__, default_split="both")
    parser.add_argument("--quick", action="store_true", help="only the fine-tuned variant, for a fast check")
    args = parser.parse_args()
    base = study.load_base(args)
    root = Path(base["output_root"])
    if not study.xoftr_available():
        raise SystemExit("weights/weights_xoftr_640.ckpt is missing. Copy it into xoftr/weights/ first.")
    variants = ([{"registration.method": "xoftr", "registration.weights": "finetuned"}] if args.quick
                else study.REGISTRATION_STUDY_VARIANTS)
    for split in study.split_list(args.split):
        rows = []
        with progress.track(root, "04_registration_study", split, variants=len(variants)) as t:
            for variant in variants:
                cfg = study.configure(base, variant, split)
                label = f"{cfg['registration']['method']}/{cfg['registration']['weights']}" \
                        f"{'/clahe' if cfg['registration']['clahe'] else ''}"
                if not Path(cfg["registration"]["checkpoint"]).is_file():
                    print(f"[skip] {label}: checkpoint {cfg['registration']['checkpoint']} missing "
                          f"(run steps/03_finetune_xoftr.py --split {split})")
                    t.item(label, "skipped", "fine-tuned checkpoint missing")
                    continue
                try:
                    summary = registration_summary(study.prepare(cfg))
                    rows.append({"split": split, "method": cfg["registration"]["method"],
                                 "weights": cfg["registration"]["weights"], "clahe": cfg["registration"]["clahe"], **summary})
                    t.item(label, "done", summary)
                except Exception as error:
                    study.log_error(root, f"registration_{split}_{label}", "prepare", f"{type(error).__name__}: {error}")
                    t.item(label, "failed", error)
                study.free_memory()
        if rows:
            write_json(root / f"registration_summary_{split}.json", rows)
            study.write_csv(root / "registration_summary.csv",
                            [r for p in sorted(root.glob("registration_summary_*.json")) for r in read_json(p)])
            print(f"Saved {root / 'registration_summary.csv'}")


if __name__ == "__main__":
    main()
