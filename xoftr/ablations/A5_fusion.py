"""A5 - Fusion architecture.

How should the thermal image enter the network?

  python ablations/A5_fusion.py              # same as: python ablations/run_study.py A5
  python ablations/A5_fusion.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A5")
