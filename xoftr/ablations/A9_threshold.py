"""A9 - Alarm threshold (no training).

Which Active-fire probability threshold reaches the recall target, and what precision does it cost?

  python ablations/A9_threshold.py              # same as: python ablations/run_study.py A9
  python ablations/A9_threshold.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A9")
