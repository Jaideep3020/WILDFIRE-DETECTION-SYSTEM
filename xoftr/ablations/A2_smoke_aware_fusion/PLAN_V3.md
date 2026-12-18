# A2 v3 plan: visibility-gated fusion that can beat the RGB reference

Status (2026-11-20): planned, **not coded, not run**. Waiting for the go to start coding.

## Why v2 failed (gate test, `gate_test.py`, verified by independent checks)

v2 claim check (graminoid held out, seed 42, 15 epochs): proposed val smoke-0.8 Active recall 0.498 vs RGB reference
0.623 (−0.125); val clean 0.677 vs 0.732. Claim not met. Report: `<results>/S_graminoid_cmx_vis_xoftr_pooled_b0_color_e15_s42_0aa85f76/gate_test/GATE_TEST.md`.

1. **The gate ignores the smoke map.** Forcing the visibility head's opacity to 0 or 1 moves the gate by ≤ 0.004 and
   no metric. The gate's output conv was zero-initialised (bias 2), so its first layer got almost no gradient and the
   opacity input stayed at its initial weights; nothing in the loss rewards using opacity. (The gate is not constant:
   it reacts to features, e.g. stage 4 is 0.73 on fire vs 0.92 on background, but it is smoke-blind.)
2. **The visibility head ≈ its fixed dark-channel prior** (learned correction ≈ 0); its smoke-map IoU 0.60 comes from
   the prior.
3. **Thermal alone carries almost no Active-fire evidence through this model** (RGB replaced by grey: test AP 0.039
   vs floor 0.040; val 0.081 vs 0.012). With RGB, thermal adds ≈ +0.01 AP, raises precision, and at matched high
   precision adds recall (+0.045 at P ≥ 0.8, test smoke). Training used no thermal or RGB dropout.
4. **Gap decomposition** (argmax Active recall, smoke 0.8): val −0.125 = RGB stream −0.147 + thermal +0.022; test
   −0.055 = −0.056 + 0.001. The proposed model's RGB stream is less smoke-robust (test smoke/clean 0.56 vs 0.79 for
   the reference; on test clean it beats the reference). Inside the thermal view thermal helps under smoke (+0.051
   val); outside it, it lowers recall (−0.058 val), because rectified RGB features feed the next encoder stage and
   attention spreads them.
5. Training curves suggest co-adaptation: v2 reaches a lower training segmentation loss (≈ 0.26 vs 0.31) yet worse
   validation; it plateaus from epoch 6 while the reference keeps improving.

Caveats: single seed (differences < ~0.04 may be noise); forced-gate probes are off the training distribution.

## Arithmetic: what has to change

About 73% of val Active pixels are inside the thermal view. If the RGB stream reaches parity with the reference:
with the outside-view leak removed ≈ +0.037 (just above the +0.03 margin); with the leak kept ≈ +0.022 (fails).
So **both RGB-stream parity and leak removal are needed.**

## Changes

`rgb_ref` (`37e5d201`) is reused unchanged. Never touch `COMMON` (it would rename `rgb_ref`). Add `PROPOSED_V3` in
`a2_settings.py`; keep `PROPOSED_V2` so `0aa85f76` / `0634e7e0` stay addressable. Every new key is validated in
`common.normalize_config` only when set (no defaults written), and `tests/test_studies.py` asserts that the names
`37e5d201`, `0aa85f76`, `0634e7e0` do not change.

1. **Thermal dropout 0.5** — `training.thermal_dropout` (existing key, PROPOSED_V3 only; 0.3 is the only fallback
   value). Half the crops train the plain RGB path (`valid = 0` → gate 0 → outputs = base RGB). Targets
   co-adaptation and makes the `rgb_only` gate probe in-distribution.
2. **Dropped crops keep the reference's labels** — new `training.dropout_keeps_view_labels`. Today the dropout
   (`dataset.py` ~467) clears `valid` *before* the footprint relabel (~469-473), so a dropped crop ignores every
   dense-smoke label (opacity > 0.6) — exactly the signal that probably makes the reference smoke-robust. Save
   `view = valid.copy()` before the dropout and relabel with `view`. RNG stream unchanged. Test: a dropped crop's
   target equals the rgb_ref crop's target.
3. **No thermal leak outside the view** — new `model.fusion_feedforward = false`. In `gated_features`
   (`model.py` ~235-240) the next RGB stage receives `base_rgb`, not the rectified RGB; the thermal continuation and
   the output `base + g·(fused − base)` stay. With all gates 0 the model is exactly the `rgb` architecture. Tests:
   forced gate 0 → logits equal an rgb-mode model with the same weights (fp32, max diff < 1e-5); outside-view logits
   do not depend on the thermal input away from borders.
4. **A gate that can use the smoke map** — new `model.gate_opacity_term = true` + `training.gate_lr_mult = 20`.
   `VisibilityGate` (`model.py` ~106-114): `z = net(cat[rgb, ir, o, trust]) + κ·(o − 0.5)`, `κ = softplus(ρ) ≥ 0`,
   ρ initialised so κ = 1 (a weak prior). Last conv initialised N(0, 1e-2) instead of zeros (bias stays 2.0, so the
   clear-scene start equals v2). `train.py` ~124: a second AdamW group for the `gate_heads.*ρ` scalars at lr × 20,
   weight decay 0 (lifts the ≈ 0.19 total-movement cap of lr 6e-5). Log κ per stage in history. **No gate-floor
   loss**: forcing thermal open lowered v2 val smoke recall (full fusion 0.421 vs learned 0.498).
5. **Conditional only** — `model.visibility_detach` (head reads `rgb.detach()`, `model.py` ~222) and per-group
   gradient clipping, added only if the S0 probe shows on stage-1 parameters ‖g_vis‖² / ‖g_seg‖² ≥ 0.5 AND the clip
   active on > 50% of steps with the head dominating. Otherwise leave out (under AdamW, and with the head's output
   layer still near zero, the expected effect is small).
6. **Tooling** (no run-name effect): `quick_check.py --setting`; `SUITES["claim"] = [("val", "none", 0)] +
   VAL_CONDITIONS` so the claim is judged in ~15-20 min before the 1.5 h test suite; `gate_test.py` val-only plan with
   κ, forced-opacity gate delta and outside-view equality; per-epoch history field `val_billow08_active_recall`
   (validation with the TRAINING billow smoke, fixed seed) so interim kills never use the test smoke generator; score
   the reference's best.pt on it once.

## Sequence (each step has a stop rule)

| Step | What | Cost | Stop if |
|---|---|---|---|
| S0 | Gradient/clip probe on v2 best.pt & last.pt (50 batches; decides change 5); score v2-e4 on val smoke 0.8; unit tests; pre-register the backup claim | ~30 min, no training | any existing run name changes or the RGB-identity test fails |
| S1 | Thermal ceiling: `model.name = "thermal"` with `{**COMMON, **ALIGNMENT}`, 4 epochs, scored on val clean **inside the thermal view** (a lower bound) | ~40 min | AP < 0.12 and in-view R@P≥0.3 < 0.15 → recall claim unreachable, go to fallback. Pass: AP ≥ 0.25 or R@P≥0.3 ≥ 0.30 |
| S2 | 4-epoch v3 screen (changes 1-4, + 5 if chosen), then gate test (val) + diagnose_visibility. No rgb_ref-e4: e4 cannot show the RGB gap | ~55 min | K1: believe_smoke − believe_clear moves the in-view gate on smoke pixels by < 0.10 at < 2 stages, or κ < 1.5 → drop change 4 and call it "robust fusion", not "smoke-aware gate". K2: outside-view recall learned − rgb_only not within 0.002 of 0 → bug, fix. K3: val smoke precision < 0.3, diagnose_visibility fails (IoU < 0.5), or val clean < v2-e4 − 0.03 → fix or stop |
| S3 | 15-epoch v3 run; then `SUITES["claim"]` only; then gate test (val) for attribution | ~1.6 h | epoch 5 best clean val recall < 0.60; epoch 8 best < 0.69 (reference 0.720 by epoch 7), or val_billow08 < reference − 0.05, or κ < 0.5 at every stage (if change 4 kept) |

**S3 PASS:** val smoke-0.8 Active recall ≥ 0.653, val smoke precision ≥ 0.3 (guards against flooding hot regions
with Active), val clean ≥ 0.712. Then the full test suite for reporting. Within 0.02 of a bound: full suite for
reporting only. Otherwise stop; spend no test-evaluation hours.

Attribution after S3 (gate test val): RGB stream = rgb_only vs 0.623 (now in-distribution); thermal = learned −
rgb_only in view; smoke-awareness = believe_smoke − believe_clear; leak = outside-view equality.

## S4 (conditional, at most one lever, each with its own 4-epoch screen and stop rule)

- **(a) Parity reached** (rgb_only val smoke ≥ 0.60, learned 0.613-0.653) but no margin, and S1 passed:
  `training.rgb_occlusion_probability = 0.2` — training-only Gaussian-noise occlusion at opacity 0.96-1.0 (not the
  test fractal generator); in-view labels kept by the footprint policy. e4 kill: gray_rgb_full val AP < 0.20 or val
  smoke precision < 0.3. Then one 15-epoch run with the S3 rules.
- **(b) RGB stream still behind** (rgb_only val smoke < 0.60 in S3): dropout did not fix co-adaptation. Only then a
  thermal adapter on the frozen RGB reference, labelled as a SEPARATE method, with a mandatory capacity control (the
  same adapter fed thermal from a shuffled frame); the claim delta is adapter − shuffled adapter.

## Fallback (S1 kill, or S3/S4 fail)

Write A2 as a negative result for Active recall: thermal ceiling, gate-test decomposition (thermal adds precision and
matched-precision recall, not standalone Active evidence), gradient probe, leak measurement. Carry the RGB reference
forward and judge the **pre-registered backup claim: val smoke-0.8 Active recall at precision ≥ 0.8 > reference +
0.03** (clean criterion unchanged). Never switch to val-smoke checkpoint selection after the fact.

## Protocol

- Single seed 42 until a pass; then seeds 43 and 44 for both rgb_ref and v3. A delta below ~0.04 is reported as
  "n/a beyond seed spread".
- Interim decisions use the training smoke generator on validation; val smoke 0.8 (test generator) is for the final
  claim only. The test smoke generator never enters training.
- Paper ablation rows (at the seeds stage): v3 without thermal dropout, without view labels, with feedforward,
  without the opacity term, with the gate-floor loss.

**Expected:** ≈ 30-35% chance to pass both criteria on seed 42; ≈ 55% to reach RGB parity (estimates, not
measurements); a clean in-distribution attribution in every outcome. Wall clock to a verdict ≈ 3.7 h; an early stop
costs ≈ 0.7-0.9 h.
