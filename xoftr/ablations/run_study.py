"""Run ONE ablation study (or the final comparison). Studies build on each other, so run them in order:

  python ablations/run_study.py list          # what each study tests
  python ablations/run_study.py A1            # baseline + XoFTR matching pairs   (start here)
  python ablations/run_study.py A2            # training hyperparameters
  ...
  python ablations/run_study.py A9            # alarm threshold for the recall target (no training)
  python ablations/run_study.py final         # baseline vs best model on both sites, full epochs
  python ablations/run_study.py A3 --quick    # a subset of variants, to check a study runs

Each study writes <results>/studies/<A?_name>/comparison_table.md and updates studies/MASTER_COMPARISON.md.
Winners are chosen on VALIDATION Active-fire recall (with precision and mIoU guards); see wildfire/ladder.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main()
