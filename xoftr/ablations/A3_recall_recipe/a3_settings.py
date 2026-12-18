"""A3 settings (recall plan, Phase 1): a stronger RGB training recipe for Active-fire recall.

Starts from A2's RGB reference (CLAHE, smoke/darkness/scale training; ablations/A2_smoke_aware_fusion/a2_settings.py)
and changes, in ONE combined run (ablated only if it helps; see ablations/RECALL_PLAN.md, Phase 1):
  - loss: class-weighted cross-entropy (1/sqrt frequency) + a focal-Tversky term on Active (alpha 0.7 weights missed
    fire, beta 0.3 false alarms; Abraham & Khan 2019) instead of plain cross-entropy;
  - scale augmentation down to 0.4x (the test site was flown at 61 m vs 30-35 m: fire looks about half as large);
  - 30 epochs instead of 15, with an exponential moving average of the weights (decay 0.999, about 2 epochs) that is
    validated and kept, to smooth checkpoint selection on the small validation set.
The official split is kept (no validation rebalancing), so the run is directly comparable with every earlier run.
Changing a value here changes the run name (a digest of the settings), so finished runs are never mixed with new ones.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "A2_smoke_aware_fusion"))
import a2_settings as A2

REFERENCE = dict(next(s[3] for s in A2.SETTINGS if s[0] == A2.CLAIM_REFERENCE))   # A2's RGB reference, unchanged
REFERENCE_EPOCHS = 15
RECIPE = {**REFERENCE,
          "training.class_weights": True,
          "training.active_tversky_weight": 1.0,
          "data.scale_range": [0.4, 1.4],
          "training.ema_decay": 0.999}
RECIPE_EPOCHS = 30

# (name, group, label, overrides, epochs)
SETTINGS = [
    ("rgb_ref", "reference", "A2 RGB reference (plain CE, scale 0.6-1.4, 15 epochs)", REFERENCE, REFERENCE_EPOCHS),
    ("recipe", "candidate", "Recall recipe: weighted CE + focal-Tversky, scale 0.4-1.4, 30 epochs, EMA", RECIPE,
     RECIPE_EPOCHS),
]

# Validation decides; test is reported. RGB-only models: no thermal conditions.
CONDITIONS = [("val", "smoke", 0.8), ("test", "smoke", 0.6), ("test", "smoke", 0.8), ("test", "dark_smoke", 0.8)]
FOCUS = [("val", "active_recall"), ("val_smoke_0.8", "active_recall")]   # both must improve by > NOISE
NOISE = 0.03
MIN_PRECISION = 0.3
