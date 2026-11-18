"""A3 - Loss and class imbalance (recall).

Which loss terms and sampling make the model miss less fire? (Active is under 4% of pixels.)

  python ablations/A3_loss_recall.py              # same as: python ablations/run_study.py A3
  python ablations/A3_loss_recall.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A3")
