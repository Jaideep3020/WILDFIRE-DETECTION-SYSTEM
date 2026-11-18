# A1 - Baseline and matching pairs

What does a plain model reach with no special techniques, with RGB only and with RGB + thermal?

**Vanilla** = MiT-B0 encoder, plain cross-entropy (no class weights, no Dice), random crops and flips only, no thermal dropout, no RGB corruption, colour thermal, the dataset's homography for alignment. 15 epochs per run; checkpoint chosen by validation mIoU.

- **Baseline (RGB only)**: every later 'Δ vs baseline' is measured against it.
- **Vanilla multimodal (RGB + thermal stacked)**: carried forward, so the next studies add one technique at a time on top of it.

**Focus: Active-fire recall** (share of Active-fire pixels found). Read it with Active precision: recall that rises while precision collapses means the model is flooding the image with false fire.

**XoFTR matching pairs (pretrained, every image):** frames 951, accepted 51, accepted without fallback 51, fallback to supplied 0, rejected sync gap 13, median inliers 454.0, median disagreement with supplied px 913.07, p90 disagreement with supplied px 1657.83. Matches and previews: `matching_pairs/`; aligned inputs: `preprocessed/`.

| Group | What changed | Val Active recall | Val Active precision | Val Active F1/Dice | Val Active IoU | Val Smoldering recall | Val mIoU | Val macro Dice | Val missed fire frames | Test Active recall | Test Active precision | Test mIoU | Test missed fire frames | Δ val recall vs baseline | Status | Run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | Baseline: RGB only (vanilla) | 0.7835 | 0.5940 | 0.6757 | 0.5102 | 0.6376 | 0.3872 | 0.4729 | 0.1791 | 0.3840 | 0.6541 | 0.2508 | 0.0502 | +0.0000 | reference (baseline) | `S_graminoid_rgb_provided_b0_color_e15_af90e9c8` |
| baseline | Vanilla multimodal: RGB + thermal stacked | 0.7439 | 0.5840 | 0.6543 | 0.4862 | 0.7304 | 0.3864 | 0.4651 | 0.0746 | 0.4020 | 0.6295 | 0.2804 | 0.0662 | -0.0397 | carried forward | `S_graminoid_early_provided_b0_color_e15_0bca7d1b` |

Validation scores are used for choices; test scores are for information only. Single runs (one seed): differences below about 0.01 may be noise. 'Missed fire frames' = share of images containing Active fire in which no Active region was raised.
