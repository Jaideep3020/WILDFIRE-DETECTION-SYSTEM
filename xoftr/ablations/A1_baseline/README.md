# A1 - Baseline and matching pairs

**Question:** what does a plain model reach with **no special techniques**, using RGB only and using RGB + thermal?

## What it runs

| # | What | Why |
|---|---|---|
| 1 | XoFTR matching pairs for every image (pretrained weights) | Checks that RGB-thermal matching works on this data. Builds the match cache that the alignment study will reuse. |
| 2 | **Baseline: RGB only, vanilla** | The reference. Every later "Δ vs baseline" is measured against this run. |
| 3 | **Vanilla multimodal: RGB + thermal stacked** | Shows whether thermal helps with no tricks at all. Carried forward to the next study. |

**Vanilla** means:

| Setting | Value |
|---|---|
| Encoder | MiT-B0 (SegFormer decoder) |
| Loss | Plain cross-entropy: no class weights, no Dice |
| Sampling and augmentation | Random crops and flips only (no fire-centred crops) |
| Robustness training | None: no thermal dropout, no RGB corruption |
| Thermal input | Colour image as supplied |
| Alignment | The dataset's own homography |
| Epochs | `studies.epochs` in the settings file (15; 1 with `--quick`). The checkpoint is chosen by validation mIoU. |

## How to run

```bash
python steps/00_make_config.py                 # once (add --quick for a 1-epoch check first)
python steps/01_data.py --split graminoid      # once: dataset audit
python ablations/A1_baseline/run.py
```

Options:
- `--no-matching` skips step 1.
- `--split canopy` uses the other held-out site. Every study must use the same site.

Re-running skips whatever is already trained and evaluated, and rewrites the table.

## What to check afterwards

`<results>/studies/A1_baseline/comparison_table.md` (and `.csv`) has one row per run:

- **Val Active recall:** the main number, the share of Active-fire pixels the model found. A low value means missed fires.
- **Val Active precision:** read it alongside recall. If recall rises while precision collapses, the model is flooding the image with false fire.
- **Val Active F1/Dice, Active IoU, Smoldering recall, mIoU, macro Dice:** the overall picture.
- **Val missed fire frames:** the share of images containing Active fire where no Active region was raised (frame-level miss rate).
- **Test columns:** for information only. Choices are never made on the test set.
- **matching_summary.json:** frames matched, accepted, fallbacks and median inliers from step 1.

Questions to answer before the next study:
1. Is the vanilla multimodal model's Active recall above the RGB baseline's?
2. Is the recall low enough to need the loss and imbalance changes planned for later?
3. Did matching accept most frames, or does alignment need attention?
