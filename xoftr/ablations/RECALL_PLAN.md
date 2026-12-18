# Why Active-fire recall is low, and the plan to raise it

Status (2026-11-21): research done, **nothing coded or run**. Sources: four read-only research tracks (missed-fire
error analysis, HotSight labels and site shift, pipeline audit, literature), with the key claims re-checked.

Setup: HotSight, graminoid held out (train/val = Canopy, 427/69 frames; test = Graminoid, 455 frames), seed 42,
MiT-B0, 15 epochs.

| Run | Val clean recall | Test clean recall | Test smoke 0.8 recall | Test precision |
|---|---|---|---|---|
| RGB reference (A2) | 0.732 | 0.336 | 0.266 | 0.729 |
| Fusion v2 (A2) | 0.677 | 0.353 | 0.211 | 0.737 |

## 1. Is something implemented wrong?

**No code bug explains the low recall.** Checked and correct: mask decoding (ASCII 49-53 → 0-4), the 255 ignore,
nearest-neighbour label resizing (half resolution loses 0 of 154 Active components on sampled frames), ImageNet
normalisation, CLAHE and haze cue identical in training and inference, tiling (512 / stride 384, full coverage),
probability upsampling to the original grid, metrics (rows = truth), calibration.

Design and reporting choices that do cost recall (sections 2-3):

- The headline number is **argmax over 5 classes**, not the calibrated detector.
- **Checkpoint selection** takes the peak of 15 noisy recalls on a 69-frame validation set that has almost no Warm.
- **Plain cross-entropy** (no class weights, no Dice), 15 epochs (≈ 6.4k iterations), MiT-B0.
- **Scale augmentation** [0.6, 1.4] does not reach the 0.5× altitude change to the test site.
- **The footprint label rule** depends on the thermal mask even for the RGB-only model (minor; 0.96% of Active
  labels).
- **XoFTR's own alignment is used on only 15 of 455 test frames, 0 of 69 validation frames and 132 of 427 training
  frames**; every other frame falls back to the dataset's manual homography (its quality gate rejects XoFTR). The
  current results are effectively manual-homography results.

## 2. Causes, ranked by how much of the ≈ 0.65 test miss they explain

1. **Site and label shift: test fire is called Warm (or Background).** Class shares:

   | Split | Active | Smoldering | Warm | Background | Unknown |
   |---|---|---|---|---|---|
   | Canopy train | 1.8% | 11.3% | 12.4% | 72.6% | 2.0% |
   | Canopy val | 1.15% | 3.2% | 1.4% | 93.6% | 0.6% |
   | Graminoid test | 3.7% | 16.2% | 33.9% | 40.9% | 5.2% |

   Where the true-Active test pixels go: RGB reference 22% Warm, 40% Background; fusion 36% Warm, 16% Background,
   8.5% Unknown. On validation only 2-5% go to Warm, so validation cannot see this error. Counting Active, Smoldering
   or Warm as "found", test recall is 0.59 (RGB) / 0.76 (fusion).
2. **Three test clips hold ≈ 70% of the misses.** Graminoid-10 holds 36% of all test Active pixels, with recall
   0.12-0.18 at precision 0.87-0.91. Its labels are wide hand-drawn bands, partly under dense real smoke, while
   Canopy fire is labelled as small tight blobs. Graminoid-12 holds 10%, recall 0.04-0.06. Without Graminoid-10
   recall is ≈ 0.46; the best clips reach 0.67-0.84, near validation level. HotSight labels are hand polygons on RGB
   (flames visible = Active); on Graminoid (flown at 61 m vs 30-35 m) Active polygons are ≈ 2× larger even though
   flames are ≈ 2× smaller in pixels, so much of each Active polygon is not flame. That caps pixel recall.
3. **Ranking failure (domain shift).** Active AP drops from 0.69-0.76 (val) to 0.49-0.51 (test); 35-38% of
   true-Active pixels score p < 0.02, which no threshold recovers.
4. **Argmax instead of the calibrated threshold.** At the validation-calibrated threshold, test recall is
   **0.52 (RGB, P 0.45) and 0.56 (fusion, P 0.42)** instead of 0.34 / 0.35, about 0.19 for free. Recall at P ≥ 0.3 is
   0.62-0.65.
5. **Synthetic smoke 0.8** costs a further 0.07-0.17, mostly as new Unknown predictions.
6. **Thermal adds little.** The thermal images are colour palettes with automatic gain (no temperature), from a
   160×120 sensor upscaled, often saturated; the trained gate ignores the smoke map, and thermal alone gives ≈ no
   Active evidence through the model. Literature (FLAME 3 segmentation) gets IR-only fire IoU 0.69 vs RGB 0.14, but
   with radiometric thermal, which HotSight does not provide.
7. **Not causes:** small fires and edges (< 0.01; misses are whole regions and interiors; test fires are larger),
   the thermal footprint (≈ 0.02), resolution.

**Smoke:** HotSight has **no smoke class**. Labels describe the material, not the smoke above it; dense smoke that
hides the ground is labelled Unknown (together with other obstructions). Pixel-level smoke detection needs either the
synthetic-opacity visibility head we already have (≈ the dark-channel prior) or a public smoke dataset (SMOKE5K,
SmokeSeg, AusSmoke/MultiNatSmoke).

## 3. Plan (each phase has a check before more GPU time is spent)

Everything below is decided on validation only; the test site is used for reporting, never for tuning.

### Phase 0: measure correctly (no training, ≈ 2-3 h, mostly evaluation)

1. **Report the detector at its operating point**: Active recall/precision at the validation-calibrated threshold as
   the main detection metric, next to argmax. Add per-clip recall, recall without Graminoid-10, frame and component
   recall, and a merged "fire" recall (Active + Smoldering) for the user's fire/no-fire question.
2. **Save predictions** for Graminoid-10 and -12 to see whether their Active pixels go to Warm or Background.
3. **Test-time augmentation at 0.5× / 0.75× / 1× scale + flip** on the existing RGB checkpoint: a free check of the
   altitude hypothesis. If 0.5× raises Graminoid recall, the scale shift matters and Phase 1 widens the scale range.
4. **Logit adjustment** (subtract τ·log prior) tuned on validation, as an alternative to the single threshold.

Check: these change no model; they show how much of the gap is measurement and scale.

### Phase 1: a stronger RGB recipe (≈ 1.5-3 h per run; the RGB model is the floor every fusion run must beat)

One combined run first, then ablate only if it helps:

- **Loss:** cross-entropy with class weights + Focal-Tversky (α 0.7, β 0.3) or Dice on Active (literature: pure focal
  loss lowered recall on clustered fire).
- **Scale range [0.4, 1.4]** (covers the 61 m altitude).
- **Longer schedule** (30-40 epochs) with **smoothed checkpoint selection** (EMA weights or the mean of the last k
  epochs), and selection on a recall + mIoU mix instead of the peak of noisy recall.
- **Validation rebalanced** toward Warm-rich Canopy flights (keeping whole flights together) so the Active/Warm
  confusion becomes visible during training.
- Then **MiT-B2** (Cityscapes-C: corrupted mIoU +9 over B0, retention 64.5% → 72%).

Check: test operating-point recall and val recall vs today's RGB reference; stop a direction that loses > 0.03 on
validation.

### Phase 2: make thermal useful, then fusion (builds on PLAN_V3)

1. **Thermal representation:** invert the palette to a single intensity channel, normalise per frame, augment with
   random gain/offset (imitates the camera's automatic gain); drop frames or clips with broken palettes (Canopy-16).
2. **Thermal ceiling:** thermal-only model, 4 epochs, scored inside the thermal view (PLAN_V3 S1). If it stays near
   zero, the recall claim cannot come from thermal and fusion work stops here.
3. **Modality dropout** (drop RGB and thermal on some crops) + **thermal auxiliary head**; then the PLAN_V3 fusion
   changes (no thermal leak outside its view, a gate that can use the smoke map) on top of the Phase 1 recipe.
4. **XoFTR:** decide whether the claim is about XoFTR. Today its own alignment is used on 3% of test frames; either
   loosen and validate its quality gate (S0 alignment checks), or describe the pipeline as "XoFTR with manual-homography
   fallback".

### Phase 3: more and better data

- **HotSight pseudo-labelled frames** (2,214 frames, not yet downloaded): add only Canopy frames for the Graminoid-test
  setting (avoid test-site leakage).
- **Fire copy-paste** and Warm-rich crop sampling.
- Report **component/frame-level recall**, which is fairer than pixel recall given the wide hand-drawn polygons.

### Phase 4: smoke (needs the user's decision)

Either (a) keep the visibility head (synthetic opacity) and check it against real smoke via Unknown regions, or (b)
add a smoke head trained on a public smoke dataset.

## 4. Expectations

- Phase 0: test operating-point recall ≈ 0.52-0.56 at precision ≈ 0.42-0.45 with no retraining (measured).
- Phase 1: literature points to moderate gains; the Graminoid-10 labels cap pixel recall regardless.
- Single seed: differences below ≈ 0.04 may be noise; confirm wins with seeds 43 and 44.
