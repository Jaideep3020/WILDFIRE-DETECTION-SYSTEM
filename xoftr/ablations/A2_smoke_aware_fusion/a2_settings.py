"""A2 pipeline definition, shared by run.py, check_alignment.py and check_pipeline.py.

Every A2 setting = A1's vanilla recipe + the parts below. Changing a value here changes the run names (the name is a
digest of the settings), so finished runs are never mixed with new ones.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wildfire import studies

# [1] Alignment: XoFTR (pretrained), one homography pooled per frame range, recorded fallback to the dataset's manual
#     homography where XoFTR fails its quality check. Chosen by check_alignment.py (S0, all 951 frames): pooled
#     XoFTR aligns 147 frames itself (15%) within 1.4 px of the manual fit and keeps working under smoke; CLAHE on the
#     RGB before matching did NOT help (46 vs 51 frames per frame, 1.54 vs 1.37 px pooled), so matching uses no CLAHE.
#     Trust "verified": every alignment that passed its checks (XoFTR or manual) counts 1.0 for the gate, so the gate
#     is not pushed away from thermal on exactly the frames XoFTR aligned (its own quality score is ~0.2 there).
#     Pass --alignment / --matching-clahe to run.py to use another option.
ALIGNMENT = {"registration.method": "xoftr_pooled", "registration.clahe": False, "registration.trust": "verified"}

# [2] Training-time degradation: smoke plumes (exact opacity recorded), low light, altitude change; labels under
#     dense smoke outside the thermal view are ignored (nothing can see the material there).
#     v2 (after the claim check: the v1 visibility head predicted almost no smoke on the unseen test smoke, smoke-map
#     IoU 0.04): three training smoke generators instead of one (soft plumes, a near-uniform veil, a broad drifting
#     cloud; none is the test generator) and smoke on 70% of crops instead of 50%.
DEGRADATION = {"training.smoke_probability": 0.7, "training.smoke_kinds": ["plume", "veil", "billow"],
               "training.smoke_severity": [0.2, 0.9],
               "training.dark_probability": 0.2, "training.dark_severity": [0.2, 0.7],
               "training.smoke_label_policy": "footprint", "training.smoke_ignore_opacity": 0.6,
               "data.scale_range": [0.6, 1.4]}

# [3] RGB-only CLAHE on the network input (after degradation); the thermal image is used as recorded.
CLAHE = {"data.rgb_clahe": True}

# [4] Detection operating point: alarm threshold chosen on validation for the highest recall with precision >= 0.3;
#     a pixel raises the alarm when its probability reaches the threshold.
DETECTION = {"evaluation.calibration_objective": "recall_at_precision", "evaluation.calibration_min_precision": 0.3,
             "evaluation.alarm_rule": "threshold"}

COMMON = {**studies.VANILLA, **DEGRADATION, **DETECTION}

# [5] Proposed: CMX two-stream fusion, per-stage gate = alignment trust x sigma(net(features, predicted smoke opacity)),
#     the visibility head supervised with the exact synthetic smoke opacity.
#     v2: a wider-context visibility head (dilated convolutions + an image-level branch; smoke is a broad veil) and a
#     stronger visibility loss (weight 1.0 instead of 0.5, plus a soft-Dice term so "no smoke anywhere" cannot win).
PROPOSED = {**COMMON, **CLAHE, **ALIGNMENT, "model.name": "cmx_vis", "model.visibility_head": "context",
            "training.visibility_weight": 1.0, "training.visibility_dice": 1.0}

# (name, group, label, overrides, evaluation suite)
SETTINGS = [
    ("rgb_ref", "reference", "RGB only + CLAHE + degradation training",
     {**COMMON, **CLAHE, **ALIGNMENT, "model.name": "rgb"}, "full"),
    ("proposed", "proposed", "Proposed: CLAHE + XoFTR + supervised visibility-gated CMX", PROPOSED, "full"),
    ("no_supervision", "ablation", "- gate supervision (visibility head learns freely)",
     {**PROPOSED, "training.visibility_weight": 0.0}, "core"),
    ("alignment_gate", "ablation", "- visibility (alignment-only gated CMX)",
     {**PROPOSED, "model.name": "cmx_gated", "training.visibility_weight": 0.0}, "core"),
    ("manual_alignment", "ablation", "- XoFTR (dataset's manual homography)",
     {**PROPOSED, "registration.method": "provided"}, "core"),
    ("no_clahe", "ablation", "- CLAHE (raw RGB network input)",
     {**PROPOSED, "data.rgb_clahe": False}, "core"),
    ("early_fusion", "ablation", "Naive early fusion + CLAHE + XoFTR + degradation training",
     {**COMMON, **CLAHE, **ALIGNMENT, "model.name": "early"}, "full"),
]
CLAIM_REFERENCE = "rgb_ref"

# Evaluation conditions (split, corruption, level). Validation: only what the choice needs. Test: reported only.
VAL_CONDITIONS = [("val", "smoke", 0.8)]
CORE_TEST = [("test", "smoke", 0.6), ("test", "smoke", 0.8), ("test", "dark_smoke", 0.8), ("test", "thermal_shift", 20)]
FULL_TEST = CORE_TEST + [("test", "smoke", 0.4), ("test", "smoke", 1.0), ("test", "dark", 0.6),
                         ("test", "thermal_off", 1), ("test", "thermal_degrade", 0.5), ("test", "smoke_tdeg", 0.8)]
SUITES = {"core": VAL_CONDITIONS + CORE_TEST, "full": VAL_CONDITIONS + FULL_TEST}
SMOKE_LEVELS = (0.4, 0.6, 0.8, 1.0)   # robustness score = mean test Active recall over these / clean recall
FOCUS = "val_smoke_0.8"              # the choice: validation Active recall under heavy smoke


def with_alignment(overrides, method=None, clahe=None):
    """Apply a different alignment (from check_alignment.py) to every setting that uses the default one."""
    out = dict(overrides)
    if out.get("registration.method") == ALIGNMENT["registration.method"] and method:
        out["registration.method"] = method
    if out.get("registration.clahe") == ALIGNMENT["registration.clahe"] and clahe is not None:
        out["registration.clahe"] = clahe
    return out
