"""A4 settings (recall plan, Phase 2): make thermal useful, then fuse it with the Phase 1 RGB recipe.

Reference: A3's recall recipe (RGB only; its finished 30-epoch run is reused, not retrained).
Candidate = the same recipe and training budget, with the visibility-gated CMX fusion (A2's cmx_vis, context
visibility head, supervised with the synthetic smoke opacity) plus the Phase 2 / PLAN_V3 changes:
  [1] thermal as one relative-heat channel (palette_to_heat) with random gain/offset, since the thermal-only check
      (phase2_thermal_check.py) found val AP 0.198 for heat vs chance-level for the colour palette;
  [2] modality dropout: thermal hidden on 50% of crops, RGB hidden (uniform smoke, opacity 1) on 10%, never both;
      crops with thermal dropped keep the labels inside the thermal view, as the RGB reference does;
  [3] a thermal auxiliary loss (weight 0.3) on the thermal stream alone, inside the thermal view;
  [4] no thermal leak outside its view (the next RGB stage gets the plain RGB features);
  [5] a gate that can use the smoke map: logit + kappa * (opacity - 0.5), kappa >= 0 learned at 20x the learning rate.
Changing a value here changes the run name (a digest of the settings), so finished runs are never mixed with new ones.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "A3_recall_recipe"))
import a3_settings as A3

REFERENCE, REFERENCE_EPOCHS = A3.RECIPE, A3.RECIPE_EPOCHS
FUSION = {**A3.RECIPE,
          "model.name": "cmx_vis", "model.visibility_head": "context",
          "training.visibility_weight": 1.0, "training.visibility_dice": 1.0,
          "data.thermal_repr": "heat", "training.thermal_gain_aug": 0.5,                     # [1]
          "training.thermal_dropout": 0.5, "training.rgb_dropout": 0.1,                      # [2]
          "training.dropout_keeps_view_labels": True,
          "training.thermal_aux_weight": 0.3,                                                # [3]
          "model.fusion_feedforward": False,                                                 # [4]
          "model.gate_opacity_term": True, "training.gate_lr_mult": 20.0}                    # [5]
FUSION_EPOCHS = A3.RECIPE_EPOCHS
SCREEN_EPOCHS = 4

# (name, group, label, overrides, epochs)
SETTINGS = [
    ("recipe", "reference", "A3 recall recipe (RGB only, 30 epochs)", REFERENCE, REFERENCE_EPOCHS),
    ("fusion", "candidate", "Phase 2: recipe + heat thermal, modality dropout, thermal aux loss, no leak, "
                            "smoke-aware gate", FUSION, FUSION_EPOCHS),
]

# Validation decides; test is reported. Thermal conditions show what the model does when thermal fails.
CONDITIONS = A3.CONDITIONS + [("test", "thermal_off", 1)]
NOISE = A3.NOISE
MIN_PRECISION = A3.MIN_PRECISION
# Verdict: smoke-0.8 validation Active recall up by more than NOISE (precision >= MIN_PRECISION), clean validation
# recall not lower than the reference by more than NOISE.
