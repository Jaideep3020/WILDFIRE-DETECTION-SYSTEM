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

## Pipeline flow

```text
HotSight pair: RGB 2688x1512  +  thermal 640x360 (colourised, non-radiometric)  +  label mask 2688x1512
  │  steps/01_data.py: audit every pair, official split file
  ▼
Alignment: thermal warped onto the RGB grid with the dataset's homography (H, scaled to the working grid)
  │  valid mask = where the warped thermal fully covers the pixel (edges eroded by 1 px)
  ▼
Working grid (long side 1344): RGB 1344x756 (area resize), thermal 1344x756 (bilinear warp), labels 1344x756 (nearest)
  │
  ├─ Training: 4 random 512x512 crops per image per epoch, random horizontal/vertical flips
  │            RGB-only model : RGB 3 channels
  │            early fusion   : RGB 3 + thermal 3 + valid mask 1 = 7 channels
  │            normalised with ImageNet mean/std -> MiT-B0 encoder -> SegFormer MLP decoder -> 5 classes
  │            unweighted cross-entropy, AdamW, cosine schedule, mixed precision
  │            validation on the working grid after every epoch; keep the best-mIoU checkpoint
  ▼
Inference: overlapping 512x512 tiles (stride 384) over the 1344x756 grid, probabilities averaged
  │        -> upsampled (bilinear) to 2688x1512 -> argmax = class per pixel
  ▼
Scoring on the original 2688x1512 label grid: per-class recall / precision / F1 (Dice) / IoU, mIoU,
frame-level detection (an Active region of at least 16 pixels above the alarm threshold)
  - val_calibration: the validation images (alarm threshold 0.5); it also picks each class's alarm
                     threshold (best pixel F1), saved as alarm_thresholds.json
  - test: the held-out site, using the thresholds calibrated on validation
```

The early-fusion model starts its first layer from the ImageNet RGB weights. The thermal channels start at 0.1 × those weights and the valid-mask channel at zero.

## Image sizes

| Stage | RGB | Thermal | Labels |
|---|---|---|---|
| Dataset files | 2688 × 1512 | 640 × 360 (upscaled on the camera from 160 × 120) | 2688 × 1512 |
| Working grid (`data.working_long_side` = 1344) | 1344 × 756 | 1344 × 756 after warping | 1344 × 756 |
| Training input | 512 × 512 crops | 512 × 512 crops | 512 × 512 crops |
| Inference | 512 × 512 tiles, stride 384 | same | n/a |
| Scored | n/a | n/a | 2688 × 1512 (original) |

## Data split (graminoid split file)

| Split | Images | Site |
|---|---|---|
| train | 427 | Canopy |
| val | 69 | Canopy |
| test | 455 | Graminoid (held-out site) |

The training and validation images come from one site, and the test images from another. The class mix differs a lot between them: Warm is 1.4% of validation pixels but 33.9% of test pixels. So validation and test scores are not expected to match. The exported `results/data_summary.json` has the exact shares.

## Parameters

| Group | Parameter | Value |
|---|---|---|
| Model | Encoder / decoder | MiT-B0 (ImageNet-pretrained) / SegFormer MLP decoder, 256 channels |
| | Classes | 5: Active, Smoldering, Warm, Background, Unknown |
| Data | Working long side | 1344 px |
| | Training crop | 512 px, 4 crops per image per epoch, random positions |
| | Fire-centred crops | 0 (off) |
| | Augmentation | Random flips only |
| | Thermal representation | Colour, as supplied |
| | Alignment | The dataset's homography (`provided`) |
| Training | Epochs / early-stopping patience | 15 / 8 (on validation mIoU) |
| | Batch size | 4 (set with `--batch-size` in step 0) |
| | Optimiser | AdamW, learning rate 6e-5, weight decay 0.01 |
| | Schedule | Cosine annealing over the epochs |
| | Loss | Unweighted cross-entropy (no class weights, no Dice) |
| | Gradient clip / mixed precision | 1.0 / on |
| | Thermal dropout / RGB corruption | 0 / 0 |
| | Seed | 42 |
| Evaluation | Inference tile / stride | 512 / 384 px |
| | Frame alarm | Active region ≥ 16 pixels above the alarm threshold: 0.5 on validation; on test, the threshold calibrated on validation (best pixel F1) |
| XoFTR matching | Input size / RANSAC threshold | 640 px long side / 6 px |
| | Acceptance | ≥ 12 matches, ≥ 10 inliers, inlier ratio ≥ 0.25, coverage ≥ 0.02, median error ≤ 6 px, sync gap ≤ 0.1 s |

`results/<run>/config.json` holds the exact settings of each run.

## Results

The measured results are in [`results/RESULTS.md`](results/RESULTS.md) and [`results/comparison_table.md`](results/comparison_table.md). To export them again after a run:

```bash
python ablations/A1_baseline/export_results.py
```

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
