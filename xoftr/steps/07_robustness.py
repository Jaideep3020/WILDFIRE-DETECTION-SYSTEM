"""STEP 7 - robustness tests for ONE trained model.

  python steps/07_robustness.py --split graminoid --model cmx_gated --backbone mit_b0 --registration provided

Re-scores the test site with synthetic fog (3 levels), smoke (3 levels), darkness (2), blur (2) on the RGB
image, and with thermal switched off. Alignment is held fixed; test labels are unchanged. These are
stress tests, not proof of robustness to real smoke. Use the same model options as in step 5.
Saved: <results>/<run_name>/evaluation/test_<corruption>_<level>_fixed_alignment/metrics.json and
<results>/robustness_summary.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _experiment_args
from wildfire import progress, study


def main():
    args, base, splits, overrides = _experiment_args.build(__doc__)
    for split in splits:
        cfg = study.configure(base, overrides, split)
        with progress.track(base["output_root"], "07_robustness", split, run=cfg["run_name"]) as t:
            study.robustness(cfg, tracker=t)
    print(f"Summary: {Path(base['output_root']) / 'robustness_summary.csv'}")


if __name__ == "__main__":
    main()
