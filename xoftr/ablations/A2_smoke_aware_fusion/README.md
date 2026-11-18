# A2 - Robust fire detection under smoke and low visibility

**Research question:** can a detection system that uses **CLAHE on RGB**, **XoFTR to align RGB and thermal**, and a **CMX gated fusion trained on smoke images** keep Active fire detectable, pixel by pixel, under **heavy smoke and low visibility**?

## Why this study

A1's smoke test ([`../A1_baseline/results/smoke/SMOKE.md`](../A1_baseline/results/smoke/SMOKE.md)) showed that a vanilla RGB + thermal model loses **more** fire recall under smoke than RGB alone: test recall fell 0.40 → 0.23 with thermal, and 0.38 → 0.27 for RGB only. Trained only on clear images, it kept relying on RGB. Stacking thermal onto RGB isn't enough; the model has to learn *when* to trust thermal.

## What the data allows (HotSight)

| Fact | Consequence for A2 |
|---|---|
| Labels describe what is **visible in RGB**; regions hidden by smoke are labelled **unknown** | Fire under *real* dense smoke has no ground truth. Synthetic smoke (exact opacity, known label underneath) is the controlled test, and a small set of real smoky frames is the reality check |
| Thermal is a **colour palette from a 160 × 120 sensor**, upscaled to 640 × 360 | No temperature values, and thermal can't outline small fires. Gains are expected mostly in **noticing** fire (frame recall) |
| The thermal camera sees **about 77%** of fire pixels | Results are reported **inside the thermal view** too; outside it, the gate falls back to RGB |
| **Manual homographies** per frame range, with clicked landmarks for about 40 ranges (`points.json`) | XoFTR's alignment error is measured at those landmarks, not just its disagreement with the manual fit |
| Sites flown at **30–35 m vs 61 m** | Random-scale training |

## The pipeline

```
Raw RGB 2688×1512 + thermal 640×360 (colour palette) + 5-class masks + homographies/landmarks
 │ [1] ALIGNMENT (once): XoFTR (no matching CLAHE: S0 showed it doesn't help), one homography pooled per frame
 │     range, recorded fallback to the manual homography; gate trust 1.0 for any verified alignment (XoFTR or manual),
 │     0 outside the thermal view or with a bad time sync
 │ [2] CACHE at 1344×756
 │ [3] TRAINING SAMPLE: crop 512, flips, random scale 0.6–1.4; smoke plume (p 0.5, exact opacity) and darkness (p 0.2);
 │     under dense smoke (opacity > 0.6) OUTSIDE the thermal view the label is ignored (nothing can see it)
 │ [4] INPUTS (same code in training and inference): haze cue = dark channel of the RAW RGB;
 │     RGB → CLAHE on lightness; thermal → unchanged
 │ [5] MODEL cmx_vis: two MiT-B0 encoders (CMX). Visibility head → predicted smoke opacity, SUPERVISED with the exact
 │     opacity of the synthetic smoke (no loss where the raw image probably already holds real smoke: 'unknown'
 │     pixels or raw dark channel > 0.6). Gate per stage = trust × σ(net(RGB feat, thermal feat, predicted opacity));
 │     fused = RGB + gate × (CMX − RGB)
 │ [6] 5 classes per pixel (SegFormer decoder); loss = CE + 0.5 × visibility BCE
 │ [7] DETECTION: alarm threshold chosen on validation for the highest recall with precision ≥ 0.3
 ▼
Per-pixel masks, overlays, predicted smoke maps; metrics under clean / smoke / dusk / thermal stress
```

Code: `wildfire/dataset.py` (`synthetic_plume`, `clahe_rgb`, `dark_channel`, `model_inputs`, `corrupt_thermal`), `wildfire/model.py` (`VisibilityHead`, `VisibilityGate`, `cmx_vis`), `wildfire/train.py` (`visibility_loss`), `wildfire/registration.py` (RGB-only matching CLAHE, `control_point_error`, `alignment_reports`), `wildfire/evaluate.py` (thermal stresses, metrics inside the thermal view, visibility score, operating point). All settings are in [`a2_settings.py`](a2_settings.py).

## What the checks found (S0 and S1 on the real data)

| Finding | Effect on the pipeline |
|---|---|
| Pooled XoFTR aligns **147 of 951 frames (15%)** itself, within **1.4 px** of the manual fit; 802 frames fall back to the manual homography. A looser quality check only adds frames with 45 px landmark error | XoFTR = automatic alignment with verified fallback; the manual homography carries most frames, so expect `manual_alignment` to differ little |
| XoFTR keeps aligning under smoke: **43/51 frames at smoke 0.6, 44/51 at 0.9**, still about 1.5 px from manual | Matching is robust to smoke; where it fails, the range's pooled homography is reused |
| CLAHE before matching **doesn't help** (46 vs 51 frames per frame; 1.54 vs 1.37 px pooled) | Matching CLAHE off; CLAHE stays on the network RGB input (tested by `no_clahe`) |
| XoFTR's own quality score is about **0.2** on the frames it aligns, below the 0.5 given to the fallback | Gate trust set to 1.0 for any verified alignment, so the gate isn't pushed away from thermal exactly where XoFTR aligned |
| Training images already contain **real smoke** (e.g. Canopy-03) | No visibility loss on probable real smoke, so the head isn't taught "no smoke" there |
| Proposed model, batch 4: **3.0 GB GPU, 0.18 s per step** | Fits the RTX 4060 easily |

## Steps

| Step | Command (from `xoftr/`) | What it does | Time |
|---|---|---|---|
| **S0** | `python ablations/A2_smoke_aware_fusion/check_alignment.py` | Compares manual vs XoFTR (per frame / pooled) × matching CLAHE (none / RGB): coverage and **landmark error**; XoFTR matching under smoke. Prints the `run.py` flags to use | ~30 min |
| **S1** | `python ablations/A2_smoke_aware_fusion/check_pipeline.py` | Real-data integrity: previews (raw / smoky / CLAHE / thermal overlay / haze / opacity / labels), value and label checks, one GPU training step (memory and speed) | ~10 min |
| (opt.) | `python ablations/A2_smoke_aware_fusion/find_smoky_frames.py` | Lists test frames with visible fire and much smoke; confirm by eye and put the ids in `real_smoke_frames.txt` | 1 min + your check |
| **S3** | `python ablations/A2_smoke_aware_fusion/run.py --only rgb_ref proposed` | **Claim check** | ~2.5 h |
| **S4** | `python ablations/A2_smoke_aware_fusion/run.py` | + all ablations | ~5 h more |
| **S5** | `... run.py --only rgb_ref proposed <best ablation> --seeds 42 43 44 --split both` | Seeds and both directions | ~12 h |

Add `--alignment ... --matching-clahe ...` from S0 if it recommends something other than the default (pooled XoFTR, no matching CLAHE, the S0 result above).

## Settings

| Name | Setting | Answers |
|---|---|---|
| `rgb_ref` | RGB only + CLAHE + degradation training | **Reference for the claim** (same preprocessing and training data, no thermal) |
| `proposed` | CLAHE + XoFTR + supervised visibility-gated CMX | **Proposed** |
| `no_supervision` | proposed, visibility head not supervised | Does training the gate on the smoke matter? |
| `alignment_gate` | proposed with the alignment-only gate (`cmx_gated`) | Does visibility-awareness matter? |
| `manual_alignment` | proposed with the dataset's manual homography | Does XoFTR matter? |
| `no_clahe` | proposed without CLAHE (input and matching) | Does CLAHE matter? |
| `early_fusion` | naive early fusion + the same training | Is a gate needed at all, or is smoke training enough? |

## Evaluation

| Condition | What it simulates | Settings |
|---|---|---|
| clean | normal view | all |
| smoke 0.4 / 0.6 / 0.8 / 1.0 | heavy smoke on RGB (a generator **never used in training**) | 0.6 and 0.8 for all; 0.4 and 1.0 for `rgb_ref`, `proposed`, `early_fusion` |
| dusk (smoke 0.8 + darkness 0.5) | smoke in low light | all |
| darkness 0.6 | low light | `rgb_ref`, `proposed`, `early_fusion` |
| thermal shifted 20 px | residual misalignment | all |
| thermal missing | thermal failure | `rgb_ref`, `proposed`, `early_fusion` |
| weak thermal (blur + fade) / smoke 0.8 + weak thermal | dense hot smoke affecting thermal too | `rgb_ref`, `proposed`, `early_fusion` |
| real smoky frames | reality check (if `real_smoke_frames.txt` exists) | `rgb_ref`, `proposed`, `early_fusion` |

**Metrics:**
- Active pixel recall and precision, frame recall
- Recall **inside the thermal view**
- Recall at the calibrated **alarm threshold**
- A **robustness score** (mean smoke recall ÷ clean recall)
- **Smoke-map IoU** of the visibility head against the test smoke's true opacity
- Seconds per frame

**Choices** use validation only: the highest validation Active recall under smoke 0.8 with precision ≥ 0.3. Test is reported only.

Results: `<results>/studies/<split>/A2_smoke_aware_fusion/comparison_table.md`.

## What would support the claim

1. **Under smoke:** `proposed` beats `rgb_ref` on validation smoke-0.8 recall by more than 0.03 (and beyond the seed spread once seeds are run).
2. **On clear images:** clean recall stays within about 0.02 of `rgb_ref`'s.
3. **Against early fusion:** `proposed` beats `early_fusion` under partial smoke, a shifted thermal image or missing thermal. Otherwise the gain comes from smoke training, not from the gate.
4. **Real smoke:** the real smoky frames point the same way.

## Limits

- **The smoke is synthetic,** for both training and testing. The generators differ, and the visibility head is scored on the unseen test smoke, but real-smoke evidence is limited to the confirmed frames. [FLAME 2](https://ieee-dataport.org/open-access/flame-2-fire-detection-and-modeling-aerial-multi-spectral-image-dataset) (real RGB/IR frames with smoke labels) could serve as an external frame-level check later.
- **Thermal is a colour palette,** not temperature, and it's low-resolution.
- **The dark channel also rises on bright flames.** The supervised visibility head is there to learn the difference.
