"""A7 - Robustness training (smoke / low visibility).

Do thermal dropout and RGB corruption training keep recall up under smoke and fog?

  python ablations/A7_robustness.py              # same as: python ablations/run_study.py A7
  python ablations/A7_robustness.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A7")
