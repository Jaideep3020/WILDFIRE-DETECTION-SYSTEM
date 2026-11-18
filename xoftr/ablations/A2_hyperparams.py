"""A2 - Training hyperparameters.

Which learning rate, batch size and crop size suit the vanilla multimodal model?

  python ablations/A2_hyperparams.py              # same as: python ablations/run_study.py A2
  python ablations/A2_hyperparams.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="A2")
