"""A1 - Baseline and matching pairs.

What does a plain model reach with no special techniques, with RGB only and with RGB+thermal?

  python ablations/A1_baseline.py              # same as: python ablations/run_study.py A1
  python ablations/A1_baseline.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A1")
