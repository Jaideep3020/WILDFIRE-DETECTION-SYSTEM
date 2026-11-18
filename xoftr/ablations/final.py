"""FINAL - Final model versus baseline.

Baseline (RGB-only vanilla) versus the carried-forward model, full epochs, both sites; robustness sweep; master table.

  python ablations/final.py              # same as: python ablations/run_study.py final
  python ablations/final.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import ladder

if __name__ == "__main__":
    ladder.main(fixed="final")
