"""A6 - Alignment (XoFTR).

Does XoFTR alignment beat the dataset's homography?

  python ablations/A6_alignment.py              # same as: python ablations/run_study.py A6
  python ablations/A6_alignment.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A6")
