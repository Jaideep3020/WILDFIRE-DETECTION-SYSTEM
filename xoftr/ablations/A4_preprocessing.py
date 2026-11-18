"""A4 - Pre-processing.

Does thermal pre-processing or a different working resolution help?

  python ablations/A4_preprocessing.py              # same as: python ablations/run_study.py A4
  python ablations/A4_preprocessing.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A4")
