# RGB-thermal wildfire segmentation on HotSight: XoFTR alignment + CMX fusion

[Open the notebook in Colab](https://colab.research.google.com/github/Jaideep3020/WILDFIRE-DETECTION-SYSTEM/blob/claude/laughing-feynman-fymle4/xoftr/xoftr_pipeline.ipynb)
(`xoftr/xoftr_pipeline.ipynb`)

This repository is a research pipeline for segmenting fire in paired visible (RGB) and thermal drone images, built to
study whether thermal imagery, properly aligned to the RGB image, improves segmentation of flames and smouldering
areas when visibility is poor. It uses the HotSight dataset, the XoFTR cross-modal matcher for alignment, and
CMX-style RGB-thermal fusion with SegFormer (MiT) encoders. Everything is organised as **separate step scripts**
that you run one after another in Google Colab, each saving its results and progress to Google Drive.

## Contents

1. [Status: what has and has not been tested](#1-status-what-has-and-has-not-been-tested)
2. [What the pipeline does](#2-what-the-pipeline-does)
3. [What you need](#3-what-you-need)
4. [Repository layout](#4-repository-layout)
5. [Quick start: the quick test](#5-quick-start-the-quick-test)
6. [Running the full study](#6-running-the-full-study)
7. [Step reference](#7-step-reference)
8. [How it works](#8-how-it-works)
9. [The ablation study](#9-the-ablation-study)
10. [Where the results are saved](#10-where-the-results-are-saved)
11. [Metrics and how to read the tables](#11-metrics-and-how-to-read-the-tables)
12. [Configuration reference](#12-configuration-reference)
13. [Resuming after a Colab disconnect or reset](#13-resuming-after-a-colab-disconnect-or-reset)
14. [Troubleshooting](#14-troubleshooting)
15. [Limitations and honest caveats](#15-limitations-and-honest-caveats)
16. [Credits and licences](#16-credits-and-licences)

---

## 1. Status: what has and has not been tested

- **Tested:** the code runs end to end on small synthetic data on CPU (18 automated tests, `cd xoftr && python -m pytest -q`).
  That covers the step-by-step run in order, the check that a step refuses to run before the one it depends on, resuming and
  skipping finished work, the saved matching pairs, pre-processed images, progress files, summary tables, masks and overlays,
  and the XoFTR fine-tuning supervision (checked against a known image shift).
- **Not tested:** any run on a GPU, on the real HotSight data, with the real XoFTR checkpoint, against Google Drive, or with
  the real Hugging Face downloads. **No accuracy result has been produced or is claimed.** The first real run is the quick test
  in section 5; if a step fails there, the error message and `status.py` tell you where.
- The numbers in the tables you will produce come from single runs (one random seed each), so small differences between
  variants may be noise.

## 2. What the pipeline does

```
HotSight RGB + thermal image pairs (Drive)
        |  step 1   audit: splits, masks, thermal frames, homographies
        v
XoFTR matches RGB <-> thermal points for every pair                   (step 2)
        |  step 3   fine-tune XoFTR on this domain (training split only)
        v
matches -> homography -> thermal warped into the RGB frame            (steps 2, 4)
        |  quality check; fallbacks; "pooled" homography per frame range
        v
pre-processed inputs: aligned thermal, valid mask, optional CLAHE     (steps 2, 4)
        |
        v
segmentation model: RGB-only / thermal-only / early / CMX / gated CMX (steps 5, 10-15)
        |  five classes: Active, Smoldering, Warm, Background, Unknown
        v
evaluation on the original-size masks, robustness tests, report       (steps 6, 7, 16, 17)
```

Why alignment matters: the RGB and thermal cameras sit side by side with different fields of view and resolutions, so the
same pixel position shows different ground points. Fusion combines the two images location by location, so misalignment
puts heat on the wrong pixels. HotSight ships a hand-fitted homography for each frame range; this pipeline tests whether
per-image XoFTR matching (pretrained, fine-tuned, or pooled over a frame range) gives better inputs than that, measured by
the final segmentation scores, not by alignment error alone.

## 3. What you need

- A Google account with Colab and an **L4 GPU runtime** (Runtime > Change runtime type). Other GPUs work but batch sizes may need changing.
- The **HotSight dataset** (original labelled `Data/` folder) in Drive, here `MyDrive/Stego-Chaos/XOFTR/HotSightDataset/`.
  Check: `HotSightDataset/Data/samples.csv`, `splits_graminoid.csv` and `splits_canopy.csv` must exist.
- The **XoFTR checkpoint** `weights_xoftr_640.ckpt` (about 42 MB) in Drive, here `MyDrive/Stego-Chaos/XOFTR/weights_xoftr_640.ckpt`.
  Use the 640 version: HotSight's thermal image is only 640x360 (upscaled from 160x120), so the 840 version adds cost, not detail.
  It comes from the XoFTR project (https://github.com/OnderT/XoFTR).
- Free space in Drive for results: the matching pairs, pre-processed images and masks are many files. The segmentation
  checkpoints add roughly a few hundred MB per model; saving masks for every variant (`--save-predictions`) is roughly 1 GB per
  variant (an estimate, not measured). Check your quota before the full study.
- Internet access in Colab, to clone this repository and download the MiT encoder weights from Hugging Face.

If your Drive paths differ, pass `--workspace` and `--dataset-dir` to step 0 (section 7).

## 4. Repository layout

```
README.md                 this guide
docs/                     design notes and research plan (background reading)
xoftr/                    the runnable pipeline
  xoftr_pipeline.ipynb    Colab notebook: one cell per step
  steps/                  one script per stage (see section 7)
  status.py               shows progress and the next command
  run_all.py              optional: runs all steps in order
  bootstrap.py            installs requirements, downloads/converts MiT-B0 and MiT-B2 weights
  config.json             default settings (copied and edited by step 0 into local_config.json)
  run.py                  earlier single-run entry point (not needed for the step workflow)
  wildfire/               the library the steps use
    dataset.py            audit, masks, homographies, training crops, corruptions
    registration.py       XoFTR matching, homography fit, quality check, pooled homography, aligned cache
    xoftr_finetune.py     XoFTR fine-tuning with homography supervision
    model.py              rgb / thermal / early / cmx / cmx_gated models and the loss
    train.py, inference.py, evaluate.py, metrics.py
    study.py              shared ablation logic, summaries, carry-forward state
    progress.py           per-step progress records
    match_export.py, preprocess_export.py   saved matching pairs and pre-processed images
  vendor/xoftr, vendor/cmx   third-party model code (see section 16)
  tests/                  automated tests
  weights/                created at run time; ignored by git (checkpoints live here)
```

## 5. Quick start: the quick test

Run this first. It uses 1 epoch, two models, one alignment variant and only the graminoid site, writes to
`results_quicktest/`, and confirms that every stage works on your real data and GPU. One-epoch scores will be poor;
the point is that nothing fails. Each block below is one Colab cell. Step 1 reads every dataset file through Drive once,
so it may take a while the first time.

**1. Mount Drive and get the code** (skip the clone if the folder already exists; use `!git pull` instead)

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone --branch claude/laughing-feynman-fymle4 --single-branch https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM
%cd /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM/xoftr
```

**2. Put the XoFTR checkpoint in place and install**

```python
!mkdir -p weights && cp /content/drive/MyDrive/Stego-Chaos/XOFTR/weights_xoftr_640.ckpt weights/
!python bootstrap.py
!ls -lh weights/
```

`weights/` should now list `weights_xoftr_640.ckpt`, `mit_b0_imagenet.pth` and `mit_b2_imagenet.pth`.

**3. The steps** (run each, check the output, then continue)

```python
!python steps/00_make_config.py --quick
!python steps/01_data.py --split graminoid
!python steps/02_match_pairs.py --split graminoid
!python steps/03_finetune_xoftr.py --split graminoid
!python steps/04_registration_study.py --split graminoid --quick
!python steps/10_baseline.py
!python steps/11_ablation_fusion.py --fusion rgb,cmx_gated --backbones mit_b0
!python steps/12_ablation_registration.py --quick
!python steps/13_ablation_preprocessing.py
!python steps/14_ablation_regularization.py
!python steps/15_final_runs.py --split graminoid
!python steps/16_final_robustness.py --split graminoid
!python steps/17_report.py
!python status.py
```

**4. Check the quick test**

```python
import os, pandas as pd
root = "/content/drive/MyDrive/Stego-Chaos/XOFTR/results_quicktest"
print(sorted(os.listdir(root)))
display(pd.read_csv(f"{root}/ablation_summary.csv").round(4))
print("problems logged:", os.path.exists(f"{root}/ablation_errors.csv"))
```

The quick test passed if `ablation_summary.csv` has rows and `ablation_errors.csv` does not exist. If a step stops with an
error, run `!python status.py` and paste the error output when asking for help. You can delete `results_quicktest/` afterwards.

## 6. Running the full study

After the quick test passes (same setup cells 1 and 2 if this is a new session):

```python
!python steps/00_make_config.py
!python steps/01_data.py --split both
!python steps/02_match_pairs.py --split both
!python steps/03_finetune_xoftr.py --split both
!python steps/04_registration_study.py --split both
!python steps/10_baseline.py
!python steps/11_ablation_fusion.py
!python steps/12_ablation_registration.py
!python steps/13_ablation_preprocessing.py
!python steps/14_ablation_regularization.py
!python steps/15_final_runs.py --split both
!python steps/16_final_robustness.py --split both
!python steps/17_report.py
!python status.py
```

Results go to `MyDrive/Stego-Chaos/XOFTR/results/`. The study trains about 20 segmentation models (half on the larger MiT-B2
encoder) plus the final runs on both sites, so expect many hours on an L4, probably more than one Colab session. It is built
to be interrupted: see section 13. To shorten it, narrow step 11 (`--fusion rgb,cmx_gated --backbones mit_b0`) or skip steps.

Or run everything with one command (still separate scripts underneath; stops at the first failure):

```python
!python run_all.py --from 1          # add --quick for the reduced version; --from N resumes at step N
```

## 7. Step reference

All commands run from the `xoftr` folder. Every step prints what it is doing, saves a progress file to
`<results>/progress/<step>__<split>.json` and can be rerun safely. `--split` takes `graminoid`, `canopy` or `both`.
`--config` defaults to `local_config.json`. Run `python steps/<script>.py --help` for all options.

| Step | Script | Purpose | Needs |
|---|---|---|---|
| 0 | `00_make_config.py` | write the settings file | none |
| 1 | `01_data.py` | audit the dataset | 0 |
| 2 | `02_match_pairs.py` | XoFTR matching pairs for every image | 1, checkpoint |
| 3 | `03_finetune_xoftr.py` | fine-tune XoFTR | 1, checkpoint |
| 4 | `04_registration_study.py` | compare alignment variants | 1 (3 for fine-tuned variants) |
| 5 | `05_train.py` | train one model (any configuration) | 1 |
| 6 | `06_evaluate.py` | calibrate and score one trained model | 5 |
| 7 | `07_robustness.py` | robustness tests for one model | 5 |
| 10 | `10_baseline.py` | baseline: RGB-only, MiT-B0 | 1 |
| 11 | `11_ablation_fusion.py` | ablation A: fusion model x encoder | 10 |
| 12 | `12_ablation_registration.py` | ablation B: alignment variant | 11 (3) |
| 13 | `13_ablation_preprocessing.py` | ablation C: thermal pre-processing | 12 |
| 14 | `14_ablation_regularization.py` | ablation D: regularisation | 13 |
| 15 | `15_final_runs.py` | winner + baseline on both sites, masks saved | 10-14 |
| 16 | `16_final_robustness.py` | robustness tests, final models | 15 |
| 17 | `17_report.py` | tables and `FINAL_RESULTS.md` | any |

### Step 0 - settings: `python steps/00_make_config.py`
Writes `local_config.json` and checks that the dataset and checkpoint exist (warnings are marked `[!]`).
Options: `--quick` (1 epoch, results folder `results_quicktest`), `--workspace PATH` (Drive folder holding the dataset and
checkpoint; results go inside it; default `/content/drive/MyDrive/Stego-Chaos/XOFTR`), `--dataset-dir PATH`, `--results-name NAME`,
`--epochs N`, `--xoftr-epochs N`, `--batch-size N`, `--data-mode drive|local`, `--cache-on-drive`, `--device`, `--out FILE`.
- `--data-mode drive` (default) reads HotSight directly from Drive; nothing is copied. `--data-mode local` first copies it to the
  Colab disk (faster reads, but the copy is repeated after every runtime reset).
- `--cache-on-drive` keeps the aligned-input cache on Drive so it survives resets; training reads from it are slower.
- Use the same options every session for the same results folder.

### Step 1 - audit the data: `python steps/01_data.py --split both`
Checks the official split counts (graminoid 427/69/455 train/val/test, canopy 406/49/496), decodes every mask strictly,
selects the recovered thermal frame where one exists, validates each frame's homography range, checks the thermal/RGB sizes, and
checks that no burn site appears in both train and test. Writes the audited manifest locally and to
`<results>/manifests/`, which is restored automatically after a Colab reset. **Verify:** the printed audit shows the expected counts.

### Step 2 - matching pairs: `python steps/02_match_pairs.py --split both [--weights finetuned]`
Runs XoFTR on every RGB-thermal pair and fits a homography from the matches, then saves everything for every image: the raw
matches (`match_cache/`), the match files and a preview image (`matching_pairs/`), and the aligned and pre-processed inputs
(`preprocessed/`). Uses the pretrained checkpoint unless `--weights finetuned` (after step 3). **Verify:** open a few
`matching_pairs/<signature>/<image>/matches.jpg` (green lines fit the homography, orange do not); the printed summary lists
accepted frames and the median disagreement with the supplied homography.

### Step 3 - fine-tune XoFTR: `python steps/03_finetune_xoftr.py --split both [--epochs N]`
Starts from the pretrained checkpoint and trains on the training split only (details in section 8). Keeps the checkpoint
that agrees best with the supplied homography on validation pairs; epoch 0 is the pretrained model, so the kept checkpoint is
never worse than pretrained on that measure. Resumes after interruption. **Verify:** `xoftr_finetune_<split>/history.csv`
(`selected=True` marks the kept epoch) and `done.json`. If the pretrained model stays selected, fine-tuning did not help
on that measure and the fine-tuned variants will behave like pretrained.

### Step 4 - alignment variants: `python steps/04_registration_study.py --split both [--quick]`
Builds the aligned inputs for five variants (pretrained; pretrained + pooled homography; pretrained + CLAHE before matching;
fine-tuned; fine-tuned + pooled) and writes one quality row each to `registration_summary.csv`. Fine-tuned variants are skipped
with a message if step 3 has not run. `--quick` runs only the fine-tuned variant. **Verify:** one row per variant; more
accepted frames, fewer fallbacks and lower disagreement are better, with the caveat in section 11.

### Steps 5, 6, 7 - one model at a time
Build blocks for a single experiment with any configuration:

```python
!python steps/05_train.py    --split graminoid --model cmx_gated --backbone mit_b0 --registration provided
!python steps/06_evaluate.py --split graminoid --model cmx_gated --backbone mit_b0 --registration provided --save-predictions
!python steps/07_robustness.py --split graminoid --model cmx_gated --backbone mit_b0 --registration provided
```

Options for all three: `--model {rgb,thermal,early,cmx,cmx_gated}`, `--backbone {mit_b0,mit_b2}`,
`--registration {provided,rgb,xoftr,xoftr_fallback,xoftr_pooled}`, `--xoftr-weights {pretrained,finetuned}`, `--matching-clahe`,
`--thermal-repr {color,gray_clahe}`, `--thermal-dropout P`, `--rgb-corruption P`, `--batch-size N`, `--epochs N`. Use identical options in
5, 6 and 7 for the same model. Step 6 first calibrates the Active and Smoldering probability thresholds on validation only,
then scores the test site; `--save-predictions` also saves masks and overlays.

### Step 10 - baseline: `python steps/10_baseline.py [--stage train|evaluate|all]`
Trains the RGB-only MiT-B0 model (run folder `graminoid_rgb_provided_b0_color`; RGB-only ignores the alignment). Every
later run reports its difference from this baseline. It also starts `ablation_state.json`.

### Steps 11-14 - the four ablation steps
```python
!python steps/11_ablation_fusion.py [--fusion rgb,thermal,early,cmx,cmx_gated] [--backbones mit_b0,mit_b2]
!python steps/12_ablation_registration.py [--quick]
!python steps/13_ablation_preprocessing.py
!python steps/14_ablation_regularization.py
```
Common options: `--split` (the site used to choose settings; **use the same in all of steps 10-16**, default graminoid),
`--stage train|evaluate|all`, `--save-predictions`, `--allow-skip`. What each varies is in section 9. A step refuses to
start if the step before it has not finished, unless `--allow-skip`.
`--stage train` trains the variants and picks the winner by validation mIoU; `--stage evaluate` scores the trained
variants on the test site later; `all` does both.

### Step 15 - final models: `python steps/15_final_runs.py --split both`
Takes the winning setting from `ablation_state.json` and trains and evaluates it and the baseline on both sites, saving masks,
colour masks, overlays, uncertainty maps and region files for every test image. For the second site, if the winner uses
XoFTR, run steps 1-3 for that site first (the step tells you if something is missing).

### Step 16 - robustness: `python steps/16_final_robustness.py --split both`
Re-scores the test site for the final and baseline models under synthetic fog (3 levels), smoke (3), darkness (2) and blur (2)
applied to the RGB image, and with thermal switched off. Alignment is held fixed and the test labels are unchanged.

### Step 17 - report: `python steps/17_report.py`
Rebuilds `ablation_summary.csv` and `robustness_summary.csv` from all finished runs, writes `FINAL_RESULTS.md` and prints
the file status. Safe to run at any time.

### Progress viewer: `python status.py`
Lists each step's status (not run / running / done / done with problems / failed) per split, the number of saved matching
pairs, pre-processed images, trained and evaluated models, logged problems, the best validation result so far, and the next
command to run. The full event history is in `<results>/progress_log.csv`.

## 8. How it works

### Data and labels
Each HotSight sample is an RGB frame (2688x1512), a colourised thermal frame (640x360, upscaled on board from a 160x120
sensor, not radiometric), a label mask and a hand-fitted IR-to-RGB homography for its frame range. Labels (ASCII digits per
pixel): 1 Active (visible flames), 2 Smoldering (smoke, no flames), 3 Warm (burned, no flames or smoke), 4 Background,
5 Unknown (obstructed). Unknown is a real class the models predict and are scored on. Internally classes are 0-4; exported
label images use 1-5. Labels were drawn on the RGB frames. Two official splits each hold one burn site out as the test set
(whole flight blocks go to validation), so every result tests generalisation to an unseen site.

### XoFTR matching and alignment
XoFTR is a transformer matcher built for visible-thermal pairs. Here it runs on grayscale images resized to 640 px (optionally
with CLAHE contrast enhancement first). Matches are converted to original-pixel coordinates and a thermal-to-RGB homography is
fitted with MAGSAC++. A quality gate accepts it only if there are enough matches and inliers, a sufficient inlier ratio and
spread, a small median error and a plausible warp; pairs whose RGB-thermal timestamp gap exceeds 0.1 s have thermal disabled.
Registration methods:

| Method | Behaviour |
|---|---|
| `provided` | use the dataset's homography |
| `rgb` | no thermal at all |
| `xoftr` | per-image homography; if rejected, thermal is switched off for that image |
| `xoftr_fallback` | per-image homography; if rejected, use the dataset's homography (recorded as a fallback) |
| `xoftr_pooled` | one homography per dataset frame range, fitted to the matches of all its frames; falls back to the dataset's homography if rejected |

`--xoftr-weights finetuned` swaps in the fine-tuned checkpoint. After alignment the thermal image is warped into the RGB frame
at working resolution (1344x756), and a **valid mask** marks where thermal data exists (the thermal camera covers only part
of the RGB view). An alignment **reliability** score from the match quality is stored with each pair.

### XoFTR fine-tuning
HotSight has no depth or camera poses, which the original XoFTR training needs. Instead the ground-truth correspondences come
from the dataset's homography combined with a random known warp of the thermal image (up to about 8% corner jitter), at 640x360.
Training augmentations: synthetic fog/smoke/darkness/blur on the RGB, brightness, contrast and noise on the thermal.
The loss follows XoFTR's coarse focal loss, fine-window focal loss and a sub-pixel term (symmetric reprojection error under the
known homography). Defaults: AdamW, learning rate 2e-5, weight decay 0.1, 8 epochs, batch size 4, backbone frozen for the first
2 epochs, normalisation statistics kept fixed. The supplied homographies are only accurate to a few pixels (the dataset reports a
2 px median and 15 px worst control-point error), so this adapts the matcher to the domain; it cannot exceed the accuracy of its
reference.

### Pre-processing
Always: ImageNet normalisation, joint crop/flip augmentation of RGB, thermal, mask and valid mask. Options compared in the
ablation: `thermal_repr=gray_clahe` replaces the colour thermal by [grayscale, CLAHE-enhanced grayscale, gradient magnitude]
(a grayscale of a colour palette is an image feature, not a temperature); `registration.clahe` applies CLAHE before matching.
Training augmentation: random crops of 512x512 (half centred on Active/Smoldering pixels), random thermal dropout (valid mask
zeroed, default 15%), random RGB fog/darkness/blur (default 25%).

### Models
All use a MiT encoder (B0 or B2, ImageNet-pretrained) and the SegFormer MLP decoder, trained for the five classes.

| Model | Structure |
|---|---|
| `rgb` | one encoder on RGB |
| `thermal` | one encoder on the aligned thermal image (masked by validity) |
| `early` | one encoder on RGB + thermal + valid mask stacked as 7 input channels |
| `cmx` | two encoders with the official CMX feature-rectification and fusion modules at each stage |
| `cmx_gated` | CMX with the thermal branch scaled by the valid mask and the alignment reliability at every stage, so it falls back to RGB where thermal is invalid. This is an extension, not a published CMX result |

Loss: class-weighted cross-entropy (weights from inverse square-root class frequency, clipped to 0.2-5) plus 0.5 x Dice. AdamW,
learning rate 6e-5, cosine schedule, mixed precision, gradient clipping 1.0, early stopping after 8 epochs without validation
mIoU improvement. The best checkpoint by validation mIoU is kept.

### Inference, evaluation and detection
Prediction is sliding-window (512x512 tiles, stride 384) over the working-resolution image; probabilities are upsampled to
the original 2688x1512 grid and scored against the original masks. Step 6 picks Active and Smoldering probability thresholds on
the validation split only. Detection is derived from segmentation: connected components of the Active and Smoldering masks above a
minimum size give boxes, centroids and mean probabilities (`regions.json`), and a frame counts as containing fire if such a region
exists. There is no separate detector network.

## 9. The ablation study

Each ablation step varies **one factor** around the best setting found so far. Candidates are compared by **validation mIoU**,
the winner is carried forward in `ablation_state.json`, and test scores are reported but never used to choose.
Every run is compared with the baseline (RGB-only, MiT-B0) in `ablation_summary.csv`.

| Step | Factor | Variants tried |
|---|---|---|
| 10 | baseline | RGB-only, MiT-B0 |
| 11 (A) | fusion x encoder | rgb, thermal, early, cmx, cmx_gated, each with MiT-B0 and MiT-B2 (dataset homography for alignment) |
| 12 (B) | alignment | xoftr, xoftr_fallback, xoftr_pooled with pretrained weights; xoftr_fallback and xoftr_pooled with fine-tuned weights; xoftr_fallback with CLAHE before matching |
| 13 (C) | thermal pre-processing | colour as-is vs grayscale + CLAHE + gradient |
| 14 (D) | regularisation | thermal dropout off; RGB corruption augmentation off |

Notes: steps 12 and 13 vary the best model that uses thermal (an RGB-only winner has nothing to align or pre-process). Larger
MiT-B2 runs use half the batch size. Run folders are named `<split>_<model>_<registration>_<b0|b2>_<thermal_repr>` plus any extra
setting, for example `graminoid_cmx_gated_provided_b0_color` or `graminoid_cmx_gated_xoftr_fallback_b0_color_weightsfinetuned`.

## 10. Where the results are saved

Everything is under the results folder (default `MyDrive/Stego-Chaos/XOFTR/results/`; `results_quicktest/` for the quick test):

```
progress/<step>__<split>.json     status, timing, per-item results of every step
progress_log.csv                  one line per event, all steps
ablation_state.json               candidates, winners and carry-forward bookkeeping
manifests/                        audited dataset manifest (restored after resets)
registration_summary.csv          alignment quality per variant (step 4)
ablation_summary.csv              every evaluated run with delta_*_vs_baseline columns
robustness_summary.csv            scores under each corruption (steps 7, 16)
ablation_errors.csv               failed or skipped experiments - exists only if there were problems
FINAL_RESULTS.md                  readable summary (step 17)
match_cache/<id>/<image>.npz      raw XoFTR matches, reused after resets
matching_pairs/<signature>/<image>/   matches.npz, matches.csv, matches.jpg, registration.json
preprocessed/<signature>/<image>/     rgb.jpg, thermal_aligned.jpg, thermal_gray_clahe_gradient.jpg,
                                      thermal_valid_mask.png, alignment_overlay.jpg, info.json (homography, reliability)
xoftr_finetune_<split>/           best.ckpt, last.ckpt, history.csv, done.json
<run_name>/                       config.json, history.csv/.json, best.pt, last.pt, train_done.json, alarm_thresholds.json,
                                  evaluation/test/metrics.json, per_image.csv, confusion_matrix.csv/.png,
                                  active_pr.json, smoldering_pr.json,
                                  predictions/<image>/labels.png, colour.png, overlay.jpg, uncertainty.png, regions.json
                                  evaluation/test_<corruption>_<level>_fixed_alignment/   robustness runs
```

`<signature>` is a hash of the registration settings, so each alignment variant has its own folder of matching pairs and
pre-processed images. `labels.png` holds class IDs 1-5; `colour.png` is the colour mask; `overlay.jpg` blends it with the RGB image.
Masks and overlays are saved for the final and baseline runs; add `--save-predictions` to a step to save them for every variant.

## 11. Metrics and how to read the tables

- **mIoU / per-class IoU / macro-F1:** computed over all test pixels at the original resolution, using confusion matrices
  (rows = true class, columns = predicted). Classes absent from both truth and prediction are excluded from macro averages.
  Unknown is scored. **Active and Smoldering IoU are the key columns**; Active covers under 4% of pixels, so mIoU alone can hide
  failures on fire.
- **footprint_mIoU:** the same score restricted to the region the thermal camera sees (from the dataset's homography), so
  alignment methods are compared on identical pixels.
- **frame_F1_active / frame_F1_smoldering:** a frame counts as positive if it contains a region of at least 16 pixels. This is
  frame-level detection, not object-detection AP.
- **delta_*_vs_baseline:** the difference from the RGB-only MiT-B0 run of the same site.
- **registration_summary.csv:** `accepted` = images with a usable alignment; `fallback_to_supplied` = images that used the
  dataset's homography; `median/p90_disagreement_with_supplied_px` = how far the XoFTR homography is from the dataset's,
  in pixels on a grid over the thermal image. **This is disagreement, not error:** the dataset's homographies are themselves
  approximate. A segmentation gain is the stronger evidence.
- **robustness_summary.csv:** scores with fog/smoke/darkness/blur on the RGB image and with thermal off. These are synthetic
  stress tests, not evidence about real smoke.
- Entropy maps (`uncertainty.png`) are an uncertainty heuristic, not calibrated probabilities.

## 12. Configuration reference

`config.json` holds defaults; step 0 writes your edited copy to `local_config.json`. Main settings:

| Key | Default | Meaning |
|---|---|---|
| `data_root` | dataset folder on Drive | where HotSight is read from |
| `drive_data_root` | empty | only used with `--data-mode local` (source of the copy) |
| `cache_root` | `/content/hotsight_cache` | aligned-input cache (Colab disk) |
| `output_root` | `.../XOFTR/results` | results folder |
| `registration.method`, `.weights`, `.clahe` | provided, pretrained, false | alignment variant (section 8) |
| `registration.resize` | 640 | matching resolution |
| `registration.min_matches/min_inliers/min_inlier_ratio/min_coverage` | 12 / 10 / 0.25 / 0.02 | quality gate |
| `registration.ransac_threshold_px`, `.max_median_error_px` | 6.0, 6.0 | homography fit and gate, in original RGB pixels |
| `registration.max_sync_gap_s` | 0.1 | larger RGB-thermal time gap disables thermal |
| `data.working_long_side` | 1344 | working resolution (scores are still at original size) |
| `data.crop_size`, `.stride` | 512, 384 | training crop and tiled-inference stride |
| `data.thermal_repr` | color | `color` or `gray_clahe` |
| `model.name`, `.backbone` | cmx_gated, mit_b0 | model and encoder |
| `training.epochs`, `.batch_size` | 40, 8 | training length and batch size |
| `training.learning_rate`, `.weight_decay`, `.dice_weight` | 6e-5, 0.01, 0.5 | optimisation |
| `training.thermal_dropout`, `.rgb_corruption_probability` | 0.15, 0.25 | augmentation |
| `training.early_stopping_patience` | 8 | epochs without validation improvement |
| `xoftr_finetune.*` | 8 epochs, batch 4, lr 2e-5 | XoFTR fine-tuning |
| `exports.save_matching_pairs`, `.save_preprocessed` | true | save per-image matching pairs and pre-processed inputs |
| `seed` | 42 | random seed |

Keep the same settings for a given results folder: resuming a run with a changed config stops with a "different
configuration" error. Use a new results folder (`--results-name`) for a different setup.

## 13. Resuming after a Colab disconnect or reset

Kept on Drive: the dataset, results, progress files, the audit, XoFTR matches, checkpoints, fine-tuned XoFTR, the code.
Lost on a runtime reset: installed packages and the aligned-input cache on the Colab disk.

To resume: mount Drive, `%cd` to the `xoftr` folder, `!git pull`, `!python bootstrap.py`, rerun step 0 with the **same options as
before**, then rerun the step that was running. Finished models, matches and steps are skipped; an interrupted model continues
from its last finished epoch (not mid-epoch). The aligned cache is rebuilt from the saved matches, which re-reads images from
Drive. In `--data-mode local`, rerun step 1 as well to copy the data again. `python status.py` shows where you were.

## 14. Troubleshooting

| Symptom | What to do |
|---|---|
| `weights_xoftr_640.ckpt is missing` | copy it into `xoftr/weights/` (section 5, cell 2). Without it, XoFTR steps are skipped and logged |
| `[missing] ... manifest ...` | run step 1 for that split (the audit has not been done or the data moved) |
| `Earlier step(s) not finished` | run the steps in order, or pass `--allow-skip` knowingly |
| a fine-tuned variant is skipped | run step 3 for that split first |
| `Run directory has a different configuration` | you changed settings mid-study; restore the old settings or use a new `--results-name` |
| CUDA out of memory | rerun step 0 with a smaller `--batch-size` (MiT-B2 runs use half of it) and rerun the step |
| Hugging Face download fails in `bootstrap.py` | rerun; MiT weights download from `nvidia/mit-b0` and `nvidia/mit-b2` |
| slow steps with data on Drive | expected: images are read through the Drive mount; `--data-mode local` copies them once per session |
| Drive quota full | free space or point `--workspace` elsewhere; `--save-predictions` and many variants use the most |
| any experiment failed | see `<results>/ablation_errors.csv` (run, stage, reason); the study continues past a failed experiment |
| Colab disconnected | section 13 |

## 15. Limitations and honest caveats

- Only synthetic-data CPU tests have been run; see section 1. Expect to fix environment-specific problems on the first real run.
- HotSight's thermal is low-resolution, colourised and non-radiometric, so grayscale conversion is not a temperature. Labels
  describe combustion state, drawn on the RGB frames.
- HotSight's accompanying paper was under review when this was written, and its licence was not yet published. Check the dataset
  card before publishing results or redistributing anything derived from it.
- The supplied homographies are approximate; XoFTR "agreement" with them is not ground-truth accuracy, and XoFTR fine-tuning adapts the
  matcher to the domain rather than proving better alignment. Smoke removes RGB texture exactly where fire is, so matching can
  fail on the hardest frames; the fallback variants exist for that reason.
- `cmx_gated` is an extension of CMX and is not a reproduction of published CMX numbers. MiT-B0/B2 with a SegFormer decoder is a
  sound baseline, not a claimed state of the art for this dataset; no published benchmark for HotSight existed to compare against.
- Single seed per experiment; with 951 labelled images and a held-out-site test, run-to-run variation can exceed small differences.
- Detection is derived from the segmentation masks (no separate detector), and frame-level F1 is not object-detection AP.
- Not included: GAN-based pre-processing, pseudo-label training (`PseudoDataset10s`), Sigma/Mask2Former/DINOv2 variants, XoFTR
  fine-tuning beyond homography supervision, and real-time/video operation.

## 16. Credits and licences

- **HotSight** dataset: https://huggingface.co/datasets/hotsightdataset/HotSight (licence pending at time of writing).
- **XoFTR**: https://github.com/OnderT/XoFTR (Apache-2.0; model code vendored in `xoftr/vendor/xoftr`; the checkpoint is not in this repo).
- **CMX**: https://github.com/huaaaliu/RGBX_Semantic_Segmentation (MIT; modules vendored in `xoftr/vendor/cmx`).
- **MiT / SegFormer** ImageNet weights: https://huggingface.co/nvidia/mit-b0 and https://huggingface.co/nvidia/mit-b2 (downloaded by `bootstrap.py`; see their model cards for terms).
- Details of what was vendored and modified: `xoftr/THIRD_PARTY.md`. What was verified: `xoftr/VERIFICATION.md`.
