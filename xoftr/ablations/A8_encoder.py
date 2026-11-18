"""A8 - Encoder size.

Does a larger encoder (MiT-B2) help?

  python ablations/A8_encoder.py              # same as: python ablations/run_study.py A8
  python ablations/A8_encoder.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A8")
