# RGB-Thermal Wildfire Segmentation on HotSight

XoFTR cross-modal alignment + CMX-style RGB-thermal fusion + SegFormer (MiT) segmentation, as a reproducible,
step-by-step research pipeline that runs in Google Colab (GPU) and can be developed on any laptop.

[Open the notebook in Colab](https://colab.research.google.com/github/Jaideep3020/WILDFIRE-DETECTION-SYSTEM/blob/claude/laughing-feynman-fymle4/xoftr/xoftr_pipeline.ipynb)
&nbsp;|&nbsp; [Contributing](CONTRIBUTING.md) &nbsp;|&nbsp; [Design notes](docs/README.md)

## Table of contents

1. [Overview](#1-overview)
2. [Repository at a glance](#2-repository-at-a-glance)
3. [Setup](#3-setup)
4. [Running the pipeline](#4-running-the-pipeline)
5. [Methodology](#5-methodology)
6. [Experiments: the ablation study](#6-experiments-the-ablation-study)
7. [Validation](#7-validation)
8. [Testing](#8-testing)
9. [Evaluation](#9-evaluation)
10. [Where the results are saved](#10-where-the-results-are-saved)
11. [Configuration reference](#11-configuration-reference)
12. [Reproducibility and resuming](#12-reproducibility-and-resuming)
13. [Development guidelines](#13-development-guidelines)
14. [FAQ](#14-faq)
15. [Troubleshooting](#15-troubleshooting)
16. [Limitations](#16-limitations)
17. [Credits and licences](#17-credits-and-licences)

---

## 1. Overview

### Problem
Drone-mounted dual cameras record a visible (RGB) image and a thermal image of the same scene. In smoke, at night, or when fire
is partly hidden, RGB alone is unreliable; thermal sees heat but is low-resolution and sits at a different position and field
of view. This project asks whether **aligning the thermal image to the RGB image and fusing the two** improves pixel-level
segmentation of fire, and which alignment and fusion choices matter.

### Approach
1. **Align** each thermal image to its RGB image with **XoFTR**, a transformer matcher for visible-thermal pairs, optionally
   fine-tuned on this domain, producing a homography and a thermal image warped into the RGB frame.
2. **Fuse and segment** with MiT (Mix Transformer) encoders and a SegFormer-style decoder, comparing RGB-only, thermal-only,
   input-stacking ("early"), CMX feature fusion, and a gated CMX variant.
3. **Compare** every variant against an RGB-only baseline with an ablation study, validate and select models on a validation
   split, and report on a **held-out burn site** the models never saw.

### Dataset
**HotSight**: 951 hand-labelled RGB-thermal frame pairs from two prescribed burns (Canopy, Graminoid), five pixel classes
(Active, Smoldering, Warm, Background, Unknown), and a hand-fitted IR-to-RGB homography per frame range.
https://huggingface.co/datasets/hotsightdataset/HotSight

### What you get
Ten-plus separate step scripts (data audit, matching, XoFTR fine-tuning, alignment study, baseline, four ablations, final runs,
robustness, report), each saving results and progress to a results folder; a Colab notebook with one cell per step; automated
tests; and a status viewer that tells you what has run and what to run next.

### Status (please read)
- **Tested:** the code runs end to end on small synthetic data on CPU, covered by automated tests (section 8).
- **Not yet tested:** a run on a GPU, on the real HotSight data, with the real XoFTR checkpoint, against Google Drive, or with
  real Hugging Face downloads. **No accuracy result has been produced or is claimed.** The first real run is the quick test in
  [section 4.1](#41-quick-test-recommended-first).
- Each experiment uses a single random seed, so small differences between variants may be noise.

---

## 2. Repository at a glance

```
README.md                 this guide
CONTRIBUTING.md           workflow, conventions and checks for working on the repo
.gitignore                keeps data, weights, results, caches and local settings out of git
.github/                  CI workflow (tests on every push) and pull request template
docs/                     design notes from the planning phase (background reading)
xoftr/                    the runnable pipeline
  xoftr_pipeline.ipynb    Colab notebook: one cell per step
  steps/                  one script per stage (section 4.3)
  status.py               shows progress and the next command to run
  run_all.py              optional: runs all steps in order
  bootstrap.py            installs requirements, downloads and converts the MiT-B0 and MiT-B2 weights
  config.json             default settings (step 0 writes your edited copy to local_config.json)
  requirements.txt        Python dependencies (torch is installed separately)
  run.py                  earlier single-run entry point (not needed for the step workflow)
  wildfire/               the library the steps use
    dataset.py            audit, mask decoding, homography ranges, training crops, synthetic corruptions
    registration.py       XoFTR matching, homography fit, quality gate, pooled homography, aligned-input cache
    xoftr_finetune.py     XoFTR fine-tuning with homography supervision
    model.py              rgb / thermal / early / cmx / cmx_gated models and the loss
    train.py, inference.py, evaluate.py, metrics.py
    study.py              ablation logic, summaries, carry-forward state
    progress.py           per-step progress records
    match_export.py, preprocess_export.py   saved matching pairs and pre-processed images
    weights.py            MiT weight download and conversion
  vendor/xoftr, vendor/cmx   third-party model code (section 17)
  tests/                  automated tests
  weights/                created at run time; git-ignored (checkpoints live here)
```

---

## 3. Setup

Two supported ways to work, and you can use both:

| | Google Colab | Laptop / workstation |
|---|---|---|
| Use it for | running the real pipeline on a GPU | development, tests, reading and editing code, small checks |
| Needs | Google account, Drive, GPU runtime (L4 intended) | Git and Python 3.10+; an NVIDIA GPU only if you want to run the real pipeline locally |
| Code lives in | a clone inside Drive | a normal clone |

### 3.1 Requirements

- **Git** and **Python 3.10 or newer** (developed and tested with Python 3.13).
- **PyTorch** and torchvision (installed separately, see below). Other packages are in `xoftr/requirements.txt`:
  numpy, opencv-python-headless, Pillow, huggingface-hub, safetensors, timm 1.0.15, einops, yacs, tqdm, matplotlib, pytest.
- **For real runs:** a CUDA GPU. The settings are intended for a 24 GB GPU (Colab L4): batch size 8 for MiT-B0 and 4 for MiT-B2
  at 512x512 crops. These batch sizes have not been run on a GPU yet. CPU is fine for tests and tiny checks, far too slow for the study.
- **Internet access** to clone the repository and download the MiT encoder weights (Hugging Face).
- **Disk / Drive space:** the dataset is about 12 GB (the hand-labelled `Data/` folder). Results add many files: matching pairs,
  pre-processed images, checkpoints (roughly a few hundred MB per model, an estimate) and, if you save masks for every variant,
  roughly 1 GB per variant (an estimate). Check your quota before the full study.

### 3.2 What to put in the workspace folder

The scripts read the dataset and the XoFTR checkpoint from one **workspace folder** and write results inside it. On Colab this
is `MyDrive/Stego-Chaos/XOFTR`; on a laptop it is any folder (default `./workspace`). Its layout:

```
<workspace>/
  HotSightDataset/            the HotSight download; must contain Data/ with samples.csv,
                              splits_graminoid.csv, splits_canopy.csv, and the Canopy/ and Graminoid/ folders
  weights_xoftr_640.ckpt      XoFTR checkpoint (about 42 MB), the 640 version
  results/ (created)          everything the pipeline writes (section 10)
  cache/ (created, optional)  aligned-input cache when it is kept outside the Colab disk
```

- **HotSight:** download the original `Data/` folder from the dataset page (not the preview files):
  `hf download hotsightdataset/HotSight --repo-type dataset --local-dir HotSightDataset --include "Data/*"`.
- **XoFTR checkpoint:** from the XoFTR project, https://github.com/OnderT/XoFTR (weights link in its README). Use the **640** file:
  HotSight's thermal image is 640x360, so the 840 version adds cost without adding thermal detail.

### 3.3 Google Colab setup

1. Open a Colab notebook with **Runtime > Change runtime type > GPU (L4)**, or open
   `xoftr/xoftr_pipeline.ipynb` from GitHub (File > Open notebook > GitHub), which contains these cells.
2. Mount Drive and clone (first time only; later use `!git pull` in the folder):

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone --branch claude/laughing-feynman-fymle4 --single-branch https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM
%cd /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM/xoftr
```

3. Install and put the checkpoint in place (adjust the workspace path if yours differs):

```python
!mkdir -p weights && cp /content/drive/MyDrive/Stego-Chaos/XOFTR/weights_xoftr_640.ckpt weights/
!python bootstrap.py
!ls -lh weights/
```

`weights/` should list `weights_xoftr_640.ckpt`, `mit_b0_imagenet.pth` and `mit_b2_imagenet.pth`.

Colab keeps Python packages and the local disk only for the life of the runtime; see [section 12](#12-reproducibility-and-resuming)
for what survives a reset.

### 3.4 Laptop / workstation setup

```bash
git clone --branch claude/laughing-feynman-fymle4 https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git
cd WILDFIRE-DETECTION-SYSTEM
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 1) PyTorch first. CPU build shown; for an NVIDIA GPU use the command from https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2) the other dependencies
pip install -r xoftr/requirements.txt

# 3) verify the installation
cd xoftr
python -m pytest -q
```

Expected: `19 passed, 1 skipped` (the skipped test needs the real XoFTR checkpoint and runs automatically once
`weights/weights_xoftr_640.ckpt` exists). The tests use small synthetic data and need no dataset or GPU.

To run real steps on the laptop (needs a GPU for anything beyond checks), put the dataset and checkpoint in a workspace folder,
copy the checkpoint into `xoftr/weights/`, then in `xoftr/`:

```bash
python bootstrap.py --skip-install                       # downloads/converts the MiT weights (internet needed)
python steps/00_make_config.py --workspace /path/to/workspace --quick
python status.py
```

On Windows, if data-loading workers misbehave, set `"num_workers": 0` under `data` in `local_config.json`. In the Colab cells in this
README, drop the leading `!` and replace `%cd` with `cd` to run them in a normal terminal.

### 3.5 Working across machines

- **Code travels through git**: edit and test on the laptop, `git push`, then `git pull` in the Colab clone.
- **Data, weights and results do not go through git** (they are git-ignored). Keep them in the workspace folder. If that folder is
  in Google Drive, Drive for Desktop shows the same files on your laptop, so `--workspace` can point at the synced folder.
- The saved dataset audit stores paths **relative to the dataset folder**, so it is valid on any machine that has the same dataset,
  wherever it is mounted.
- Use the same `local_config.json` settings for a given results folder (section 12).
- Guidelines for contributing, branches and commits are in [CONTRIBUTING.md](CONTRIBUTING.md); a summary is in
  [section 13](#13-development-guidelines).

### 3.6 Verify your setup

```bash
cd xoftr
python -m pytest -q                      # unit and integration tests on synthetic data
python steps/00_make_config.py --workspace <your workspace> --quick     # prints [!] for anything missing
python status.py                         # shows the results folder and the next command
```

---

## 4. Running the pipeline

Every stage is a **separate script** in `xoftr/steps/`. Each prints what it is doing, saves its results, writes a progress record
to `<results>/progress/`, and can be rerun safely (finished work is skipped; interrupted training resumes from its last finished
epoch). `--split` accepts `graminoid`, `canopy` or `both`. Run `python steps/<script>.py --help` for all options. In Colab put `!`
before each command. All commands run from the `xoftr` folder.

### 4.1 Quick test (recommended first)

One epoch per model, two models, one alignment variant, graminoid only, results in `results_quicktest/`. It confirms that every stage
works on your real data and GPU; its scores will be low and meaningless.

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

Check it:

```python
import os, pandas as pd
root = "/content/drive/MyDrive/Stego-Chaos/XOFTR/results_quicktest"
print(sorted(os.listdir(root)))
display(pd.read_csv(f"{root}/ablation_summary.csv").round(4))
print("problems logged:", os.path.exists(f"{root}/ablation_errors.csv"))
```

It passed if the summary has rows and `ablation_errors.csv` does not exist. Otherwise run `python status.py` and look at the error
of the step that stopped.

### 4.2 Full study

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

Results go to `<workspace>/results/`. The study trains about 20 segmentation models (half on MiT-B2) plus the final runs on both
sites: expect many hours on an L4, probably more than one session. It is built to be interrupted (section 12). To shorten it, narrow
step 11 (`--fusion rgb,cmx_gated --backbones mit_b0`). `python run_all.py [--quick] [--from N]` runs all the steps in order and
stops at the first failure.

### 4.3 Step reference

| Step | Script | Purpose | Needs |
|---|---|---|---|
| 0 | `00_make_config.py` | write the settings file | none |
| 1 | `01_data.py` | audit the dataset (once per dataset) | 0 |
| 2 | `02_match_pairs.py` | XoFTR matching pairs for every image | 1, checkpoint |
| 3 | `03_finetune_xoftr.py` | fine-tune XoFTR on the training split | 1, checkpoint |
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
| 16 | `16_final_robustness.py` | robustness tests for the final models | 15 |
| 17 | `17_report.py` | summary tables and `FINAL_RESULTS.md` | any |

**Step 0 - settings.** `python steps/00_make_config.py` writes `local_config.json` and checks that the dataset and checkpoint exist
(missing items are marked `[!]`). Options: `--quick`, `--workspace PATH`, `--dataset-dir PATH`, `--results-name NAME`, `--epochs N`,
`--xoftr-epochs N`, `--batch-size N`, `--device cuda|cpu` (default: cuda if available), `--data-mode drive|local`, `--cache-on-drive`,
`--cache-dir PATH`, `--out FILE`. `--data-mode drive` (default) reads HotSight in place; `local` first copies it to the local disk (faster
reads, repeated after each Colab reset). `--cache-on-drive` keeps the aligned-input cache with the results (survives resets, slower
training reads). Reuse the same options for the same results folder.

**Step 1 - audit.** `python steps/01_data.py --split both [--force]`. Verifies the official split counts (graminoid 427/69/455
train/val/test, canopy 406/49/496), decodes every mask strictly, selects the recovered thermal frame where one exists, validates each
frame's homography range, records image sizes and class pixel counts, and checks that no burn site appears in both train and test.
It fingerprints every file, so it is run **once per dataset**; the result is saved under `<results>/manifests/` with relative paths and
reused afterwards (use `--force` if the dataset files change). *Verify:* the printed audit shows the expected counts.

**Step 2 - matching pairs.** `python steps/02_match_pairs.py --split both [--weights finetuned]`. Runs XoFTR on every pair, fits a
homography, and saves for every image the raw matches, a match file and preview, and the aligned and pre-processed inputs. *Verify:* open
a few `matching_pairs/<signature>/<image>/matches.jpg` (green lines fit the homography, orange do not); the printed summary lists accepted
frames and the median disagreement with the supplied homography.

**Step 3 - XoFTR fine-tuning.** `python steps/03_finetune_xoftr.py --split both [--epochs N]`. Trains on the training split only;
keeps the checkpoint that agrees best with the supplied homography on validation pairs (epoch 0 is the pretrained model, so the kept
checkpoint is never worse than pretrained on that measure). Resumable. *Verify:* `xoftr_finetune_<split>/history.csv` (`selected=True`
marks the kept epoch) and `done.json`. If epoch 0 stays selected, fine-tuning did not help on that measure.

**Step 4 - alignment variants.** `python steps/04_registration_study.py --split both [--quick]`. Builds aligned inputs for five variants
(pretrained; pretrained + pooled; pretrained + CLAHE before matching; fine-tuned; fine-tuned + pooled) and writes one quality row each to
`registration_summary.csv`. Fine-tuned variants are skipped with a message if step 3 has not run.

**Steps 5, 6, 7 - one model at a time.**

```python
!python steps/05_train.py      --split graminoid --model cmx_gated --backbone mit_b0 --registration provided
!python steps/06_evaluate.py   --split graminoid --model cmx_gated --backbone mit_b0 --registration provided --save-predictions
!python steps/07_robustness.py --split graminoid --model cmx_gated --backbone mit_b0 --registration provided
```

Options: `--model {rgb,thermal,early,cmx,cmx_gated}`, `--backbone {mit_b0,mit_b2}`, `--registration {provided,rgb,xoftr,xoftr_fallback,xoftr_pooled}`,
`--xoftr-weights {pretrained,finetuned}`, `--matching-clahe`, `--thermal-repr {color,gray_clahe}`, `--thermal-dropout P`, `--rgb-corruption P`,
`--batch-size N`, `--epochs N`. Use identical options in 5, 6 and 7 for the same model.

**Steps 10-14 - baseline and ablations.** Described in [section 6](#6-experiments-the-ablation-study). Common options: `--split` (the site
used to choose settings; **use the same one in steps 10-16**, default graminoid), `--stage train|evaluate|all`, `--save-predictions`,
`--allow-skip`.

**Step 15 - final models.** `python steps/15_final_runs.py --split both`. Trains and evaluates the winning setting and the baseline on both
sites and saves masks, colour masks, overlays, uncertainty maps and region files for every test image. If the winner uses XoFTR on the second
site, run steps 1-3 for that site first (the step tells you if something is missing).

**Step 16 - robustness.** `python steps/16_final_robustness.py --split both`.

**Step 17 - report.** `python steps/17_report.py`. Rebuilds the summary tables from all finished runs and writes `FINAL_RESULTS.md`.

**Progress viewer.** `python status.py` lists each step's status (not run / running / done / done with problems / failed) per split,
the number of saved matching pairs, pre-processed images, trained and evaluated models, logged problems, the best validation result so
far, and the next command to run. The full event history is `<results>/progress_log.csv`.

---

## 5. Methodology

### 5.1 Research questions
1. Does adding aligned thermal imagery improve segmentation over RGB-only on a burn site the model has not seen?
2. Which fusion level works best here: input stacking, CMX feature fusion, or gated CMX feature fusion?
3. Does per-image XoFTR alignment (pretrained, fine-tuned, pooled over a frame range) give better segmentation than the dataset's
   hand-fitted homography?
4. How do the models degrade under synthetic fog, smoke, darkness, blur, and when the thermal image is unavailable?

### 5.2 Data and labels
Each HotSight sample is an RGB frame, a colourised thermal frame, a label mask and a homography for its frame range. Labels, one digit
per pixel: **1 Active** (visible flames), **2 Smoldering** (smoke, no flames), **3 Warm** (burned, no flames or smoke), **4 Background**,
**5 Unknown** (obstructed view). Unknown is a real class that models predict and are scored on. Internally classes are 0-4; exported label
images use 1-5. Labels were drawn on the RGB frames, so thermal is evidence, not ground truth. The thermal camera covers a narrower view
than the RGB camera, so part of each RGB frame has no thermal data. Two official **burn-held-out splits** (graminoid-out and canopy-out)
each test on an unseen site; whole flight blocks go to validation. Class balance is skewed: Active is under 4% of pixels in every split.

### 5.3 Image and tensor sizes

| Stage | Size | Notes |
|---|---|---|
| Source RGB | 2688 x 1512 | PNG; label masks have the same size |
| Source thermal | 640 x 360 | colourised PNG, upscaled on board from a 160 x 120 sensor, non-radiometric |
| XoFTR input | 640 x 360 per image | grayscale; dimensions rounded to multiples of 8 |
| XoFTR feature grids | coarse 80 x 45 (1/8), fine 320 x 180 (1/2), fine window 5 x 5 | cross-modal matching at coarse level, refined to sub-pixel |
| Homography | maps original thermal pixels to original RGB pixels | RANSAC threshold 6 px in original RGB pixels |
| XoFTR fine-tuning | 640 x 360 | thermal randomly perspective-warped, corner jitter up to 8% |
| Working resolution | 1344 x 756 | RGB, label and warped thermal after alignment (scale 0.5) |
| Training crop | 512 x 512 | 4 random crops per image per epoch, half centred on Active/Smoldering pixels |
| Tiled inference | 512 x 512, stride 384 | over the 1344 x 756 image; probabilities averaged where tiles overlap |
| Encoder feature maps (512 crop) | 128, 64, 32, 16 | strides 4, 8, 16, 32 |
| Decoder | fused at 1/4 resolution, upsampled to the input size | |
| Final scoring | 2688 x 1512 | probabilities resized bilinearly to the original grid and compared with the original masks |

### 5.4 Pre-processing
- **Always:** ImageNet mean/std normalisation; identical flips and crops applied to RGB, thermal, label and valid mask; PNG masks decoded
  strictly (digits 1-5 only); the recovered thermal frame used where the dataset provides one (87 frames had RGB blended into the thermal).
- **Thermal warp:** the thermal image is warped into the RGB frame at working resolution with linear interpolation. A **valid mask** marks
  where warped thermal data exists (support eroded by one pixel so interpolated edges are not valid). Pairs whose RGB-thermal timestamp
  gap exceeds 0.1 s have thermal switched off.
- **Options compared in the ablation:** `thermal_repr=gray_clahe` replaces the colour thermal by three channels
  [grayscale, CLAHE-enhanced grayscale (clip 2.0, 8 x 8 tiles), gradient magnitude]; `registration.clahe` applies CLAHE to the matching
  inputs. A grayscale of a colour palette is an image feature, not a temperature.
- **Training augmentation:** random thermal dropout (valid mask zeroed, probability 0.15), random RGB fog / darkness / blur (probability
  0.25, severity 0.1-0.5), horizontal and vertical flips.

### 5.5 XoFTR alignment
XoFTR is a detector-free, coarse-to-fine transformer matcher trained for visible-thermal image pairs. Here it matches the grayscale RGB
and thermal images at 640 x 360. Matches are converted to original-pixel coordinates and a thermal-to-RGB homography is fitted with MAGSAC++.
A **quality gate** accepts the fit only if it has at least 12 matches and 10 inliers, an inlier ratio of at least 0.25, inlier coverage of at
least 2% of the image, a median reprojection error of at most 6 px, and a plausible warp (convex, not folded, sensible footprint). An
alignment **reliability** score, ratio x min(1, coverage/0.15) x exp(-error/6), accompanies each accepted pair.

| Method | Behaviour |
|---|---|
| `provided` | use the dataset's homography |
| `rgb` | no thermal |
| `xoftr` | per-image homography; thermal switched off for an image whose fit is rejected |
| `xoftr_fallback` | per-image homography; a rejected fit falls back to the dataset's homography (recorded) |
| `xoftr_pooled` | one homography per dataset frame range, fitted to the matches of all its frames; falls back to the dataset's homography if rejected |

`--xoftr-weights finetuned` uses the fine-tuned checkpoint.

### 5.6 XoFTR fine-tuning
HotSight has no depth maps or camera poses, which the original XoFTR training uses. Instead, ground-truth correspondences come from the
dataset's homography combined with a random known perspective warp of the thermal image. The loss follows XoFTR: a coarse focal loss on the
dual-softmax match matrix, a fine-window focal loss, and a sub-pixel term (symmetric reprojection error under the known homography).
Training augmentations: synthetic fog/smoke/darkness/blur on RGB; brightness, contrast and noise on thermal. Defaults: AdamW, learning rate
2e-5, weight decay 0.1, 8 epochs, batch size 4, backbone frozen for the first 2 epochs, normalisation statistics kept fixed, training
split only. The kept checkpoint is the one with the best validation agreement with the supplied homography. Because those homographies
are accurate only to a few pixels (the dataset reports a 2 px median and 15 px worst control-point error), fine-tuning adapts the matcher
to the domain; it cannot exceed the accuracy of its reference.

### 5.7 Models and segmentation techniques
All models use a **Mix Transformer (MiT) encoder** with overlapped patch embedding and efficient spatially-reduced self-attention, and a
**SegFormer-style all-MLP decoder** (each of the four scales projected to 256 channels, upsampled to 1/4 resolution, concatenated, fused
by a 1x1 convolution with batch norm and ReLU, dropout 0.1, 1x1 classifier for 5 classes). Encoders are ImageNet-pretrained.

| Encoder | Embedding dims | Depths | Parameters (full dual-branch model with decoder) |
|---|---|---|---|
| MiT-B0 | 32, 64, 160, 256 | 2, 2, 2, 2 | 11.2 M |
| MiT-B2 | 64, 128, 320, 512 | 3, 4, 6, 3 | 65.5 M |

| Model | Structure |
|---|---|
| `rgb` | one encoder on RGB |
| `thermal` | one encoder on the aligned thermal image (masked by validity) |
| `early` | one encoder on RGB, thermal and the valid mask stacked as 7 input channels |
| `cmx` | two encoders (RGB and thermal) with the official CMX modules at every stage: a **feature rectification module** that exchanges channel-wise and spatial-wise weights between the streams (lambda 0.5 each), then a **feature fusion module** using cross-attention (8 heads) and a channel embedding |
| `cmx_gated` | `cmx` with the thermal branch and the rectified/fused features scaled by the valid mask and the alignment reliability at each stage, so the model falls back to RGB where thermal is invalid. This is an extension, **not a published CMX result** |

### 5.8 Training
Class-weighted cross-entropy (weights from inverse square-root class frequency, floor 1e-4, normalised and clipped to 0.2-5) plus 0.5 x
Dice loss; padded pixels are ignored. AdamW (learning rate 6e-5, weight decay 0.01), cosine schedule over the configured epochs, mixed
precision, gradient clipping at 1.0, early stopping after 8 epochs without validation mIoU improvement. Crops are random with
probability 0.5 of being centred on a fire pixel to counter the class imbalance. State (model, optimiser, scheduler, scaler, random
generators) is saved after every epoch for exact resuming.

### 5.9 Inference and detection
Prediction is sliding-window over the working-resolution image, averaging softmax probabilities in overlaps, then resized to the original
grid. **Detection is derived from the segmentation**: connected components of the Active and Smoldering predictions above a minimum
size (16 pixels) give boxes, centroids, areas and mean probabilities (`regions.json`); a frame is positive for a class if such a component
exists. Probability thresholds for the two fire classes are chosen on the validation split only (step 6). There is no separate detector network.

---

## 6. Experiments: the ablation study

An **ablation study** compares variants that differ in one factor, against a baseline. Each ablation step varies one factor around the best
setting found so far; the variant with the best **validation mIoU** is carried forward (stored in `ablation_state.json`). Test scores are
reported but never used to choose. Every run is compared with the **baseline** (RGB-only, MiT-B0; it uses no thermal, so alignment does not apply to it) in
`ablation_summary.csv` through `delta_*_vs_baseline` columns.

| Step | Factor | Variants |
|---|---|---|
| 10 | baseline | RGB-only, MiT-B0 |
| 11 (A) | fusion x encoder | rgb, thermal, early, cmx, cmx_gated, each with MiT-B0 and MiT-B2; alignment = dataset homography |
| 12 (B) | alignment | xoftr, xoftr_fallback, xoftr_pooled (pretrained); xoftr_fallback, xoftr_pooled (fine-tuned); xoftr_fallback with CLAHE before matching |
| 13 (C) | thermal pre-processing | colour as-is vs grayscale + CLAHE + gradient |
| 14 (D) | regularisation | thermal dropout off; RGB corruption augmentation off |

Steps 12 and 13 vary the best model that uses thermal (an RGB-only winner has nothing to align or pre-process). MiT-B2 runs use half the
batch size. Run folders are named `<split>_<model>_<registration>_<b0|b2>_<thermal_repr>` plus any extra setting, e.g.
`graminoid_cmx_gated_provided_b0_color` or `graminoid_cmx_gated_xoftr_fallback_b0_color_weightsfinetuned`. Steps 11-14 accept
`--stage train` (train and choose winners), `--stage evaluate` (score on the test site later) or `--stage all`. A step refuses to run
before the step it depends on unless `--allow-skip` is given.

---

## 7. Validation

Validation here means the checks that keep the experiments trustworthy; none of them touches test labels.

**Data validation (step 1).** Official split counts; exactly the expected mask length and only digits 1-5; every frame's homography range
exists and is a valid matrix; image sizes recorded; recovered thermal frames used where available; no burn site in both train and test;
train, validation and test frames partition the dataset. The audit is saved and reused.

**Alignment validation (steps 2-4).** Each fit passes the quality gate (section 5.5) or is rejected/fallen back and recorded; match
previews (`matches.jpg`) and `registration.json` per image allow visual inspection; `registration_summary.csv` counts accepted, fallback
and rejected frames and gives the disagreement with the dataset's homography. XoFTR fine-tuning is validated each epoch on validation-split
pairs, and the pretrained model (epoch 0) is the reference.

**Training validation (steps 5, 10-15).** After every epoch the model predicts the whole validation split with tiled inference and its
mIoU is computed; the best epoch is kept (`best.pt`), the history is saved (`history.csv`), and training stops early without improvement.
Validation uses whole flight blocks, so neighbouring frames of one flight never straddle train and validation.

**Selection and calibration.** Ablation winners are chosen by validation mIoU only. The Active and Smoldering probability thresholds are
chosen from validation precision-recall curves only.

**Run validation before long runs.** Use the quick test ([section 4.1](#41-quick-test-recommended-first)), `python status.py`, the
"verify" notes in [section 4.3](#43-step-reference), and `ablation_errors.csv` (should not exist after a clean run).

---

## 8. Testing

Automated tests run on small synthetic data and need no dataset, GPU or downloads:

```bash
cd xoftr
python -m pytest -q          # expected: 19 passed, 1 skipped
```

The skipped test (real XoFTR checkpoint forward pass) runs when `weights/weights_xoftr_640.ckpt` exists. CI (`.github/workflows/tests.yml`)
runs the suite on CPU for every push and pull request; it has not run on GitHub yet, so check the Actions tab after the first push.

| Area | What the tests check |
|---|---|
| Data | ASCII masks decode correctly and bad masks are rejected; Unknown is kept and scored; homography direction and frame ranges; saved audit is portable across machines and restored after a reset |
| Alignment | bad synchronisation disables thermal without dropping the sample; matching-pair export with zero and several matches; real XoFTR checkpoint inference (skipped without it) |
| Models | forward passes of `rgb`, `thermal`, `early`, `cmx`; no thermal leakage when the valid mask is zero; tiling covers image edges |
| Training | one-epoch training, resuming from a checkpoint, calibration, evaluation and exported masks |
| XoFTR fine-tuning | ground-truth correspondences against a known image shift; the loop runs and saves checkpoints and history |
| Pipeline | the step scripts run in order, refuse to run out of order, can train and evaluate in separate stages, skip finished work, and write matching pairs, pre-processed images, progress files, summaries, masks, overlays and the report |
| Notebook / config | every notebook cell compiles and every `!python steps/...` line names an existing script; step 0 writes a valid settings file |

Integration testing on real data is the quick test; there is no automated test with the real dataset, so the first real run may expose
environment-specific problems.

---

## 9. Evaluation

**Protocol.** Models are trained on the training split, selected on validation, and scored once on the held-out test site. The primary
split is graminoid-out (settings chosen there); the final runs are scored on both official splits. Scores are computed over all test
pixels at the original 2688 x 1512 resolution.

**Metrics** (from confusion matrices; rows are true classes):

| Metric | Definition |
|---|---|
| IoU (per class) | TP / (TP + FP + FN) |
| mIoU | mean IoU over classes present in truth or prediction |
| F1 / Dice | 2TP / (2TP + FP + FN); identical definitions, reported as macro-F1 |
| Pixel accuracy | correct pixels / all pixels |
| Precision / recall | per class, in `metrics.json` |
| Footprint scores | the same metrics restricted to the region the thermal camera sees (from the dataset's homography), so alignment methods are compared on identical pixels |
| Frame detection F1 | a frame is positive for Active (or Smoldering) if it contains a component of at least 16 pixels; this is frame-level, **not** object-detection AP |
| Precision-recall curves | 1000-bin pixel approximation for Active and Smoldering, with approximate average precision |
| Time and memory | segmentation seconds per frame and peak GPU memory (registration is timed separately and excluded) |

Active and Smoldering IoU are the key columns; Active covers under 4% of pixels, so mIoU alone can hide failures on fire.

**Robustness evaluation** (steps 7 and 16): the test site is re-scored with synthetic fog (3 levels), smoke (3), darkness (2) and blur
(2) applied to the RGB image, and with thermal switched off, holding alignment fixed and labels unchanged. These are stress tests, not
evidence about real smoke.

**Reading the tables.** `ablation_summary.csv`: one row per evaluated run, with test and validation scores and `delta_*_vs_baseline`
columns. `registration_summary.csv`: `accepted`, `fallback_to_supplied`, and `median / p90_disagreement_with_supplied_px` (disagreement with
the dataset's homography, **not** ground-truth error, because those homographies are themselves approximate; a segmentation gain is
stronger evidence). `robustness_summary.csv`: scores per corruption and level. `FINAL_RESULTS.md`: the winners and the final-vs-baseline table.
Per-image results are in `<run>/evaluation/test/per_image.csv`, confusion matrices in `confusion_matrix.csv/png`.

---

## 10. Where the results are saved

Everything is under the results folder (`<workspace>/results/`, or `results_quicktest/`):

```
progress/<step>__<split>.json     status, timing, per-item results and the code version (git commit) of every step
progress_log.csv                  one line per event, all steps
ablation_state.json               candidates, winners and carry-forward bookkeeping
manifests/                        saved dataset audit (relative paths; reused on any machine)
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
                                  evaluation/test/ metrics.json, per_image.csv, confusion_matrix.csv/.png,
                                    active_pr.json, smoldering_pr.json,
                                    predictions/<image>/ labels.png, colour.png, overlay.jpg, uncertainty.png, regions.json
                                  evaluation/test_<corruption>_<level>_fixed_alignment/   robustness runs
```

`<signature>` is a hash of the registration settings, so each alignment variant has its own folder. `labels.png` holds class IDs 1-5,
`colour.png` the colour mask, `overlay.jpg` a blend with the RGB image, `uncertainty.png` normalised prediction entropy. Masks and overlays
are saved for the final and baseline runs; add `--save-predictions` to a step to save them for every variant.

---

## 11. Configuration reference

`xoftr/config.json` holds defaults; step 0 writes your edited copy to `local_config.json`.

| Key | Default | Meaning |
|---|---|---|
| `data_root` | dataset folder | where HotSight is read from |
| `drive_data_root` | empty | source of the copy when `--data-mode local` |
| `cache_root` | `/content/hotsight_cache` on Colab, `<workspace>/cache` elsewhere | aligned-input cache |
| `output_root` | `<workspace>/results` | results folder |
| `device` | cuda if available, else cpu | compute device |
| `registration.method`, `.weights`, `.clahe` | provided, pretrained, false | alignment variant |
| `registration.resize` | 640 | matching resolution (longest side) |
| `registration.min_matches / min_inliers / min_inlier_ratio / min_coverage` | 12 / 10 / 0.25 / 0.02 | quality gate |
| `registration.ransac_threshold_px`, `.max_median_error_px` | 6.0, 6.0 | fit and gate, in original RGB pixels |
| `registration.max_sync_gap_s` | 0.1 | larger RGB-thermal gap disables thermal |
| `data.working_long_side` | 1344 | working resolution (scores are still at original size) |
| `data.crop_size`, `.stride` | 512, 384 | training crop; tiled-inference stride |
| `data.patches_per_image`, `.fire_crop_probability` | 4, 0.5 | crops per image per epoch; fire-centred share |
| `data.thermal_repr` | color | `color` or `gray_clahe` |
| `data.num_workers` | 4 | data-loading workers (0 on problematic systems) |
| `model.name`, `.backbone`, `.decoder_dim` | cmx_gated, mit_b0, 256 | model, encoder, decoder width |
| `training.epochs`, `.batch_size` | 40, 8 | training length and batch size |
| `training.learning_rate`, `.weight_decay`, `.dice_weight` | 6e-5, 0.01, 0.5 | optimisation |
| `training.thermal_dropout`, `.rgb_corruption_probability` | 0.15, 0.25 | augmentation |
| `training.early_stopping_patience` | 8 | epochs without validation improvement |
| `xoftr_finetune.*` | 8 epochs, batch 4, lr 2e-5, 2 frozen epochs | XoFTR fine-tuning |
| `evaluation.alarm_probability`, `.alarm_min_pixels` | 0.5, 16 | default threshold; minimum region size |
| `exports.save_matching_pairs`, `.save_preprocessed` | true | save per-image matching pairs and pre-processed inputs |
| `seed` | 42 | random seed |

---

## 12. Reproducibility and resuming

- **Seeds and configuration:** seed 42 by default; each run folder stores its `config.json`. Resuming a run with a changed config stops
  with a "different configuration" error; use a new `--results-name` for a different setup.
- **Code version:** every `progress/*.json` records the short git commit. Tag a commit (`git tag study-v1`) when you report results.
- **Dataset version:** the audit records a content hash of every input file and the image sizes; the dataset's Hugging Face revision is in
  its `download_provenance.json` if you downloaded it with the Hub tools.
- **Not bit-exact:** GPU kernels and mixed precision are not deterministic, and each experiment uses one seed.

**After a Colab disconnect or reset.** Kept on Drive: the dataset, results, progress files, the saved audit, XoFTR matches, checkpoints,
fine-tuned XoFTR and the code. Lost: installed packages and the aligned-input cache on the Colab disk. To resume: mount Drive, `%cd` into
`xoftr`, `!git pull`, `!python bootstrap.py`, rerun step 0 with the **same options as before**, then rerun the step that was running.
Finished models, matches and steps are skipped; an interrupted model continues from its last finished epoch (not mid-epoch). The audit is
restored automatically; the aligned cache is rebuilt from the saved matches, which re-reads the images from Drive. With
`--data-mode local`, rerun step 1 to copy the data again. `python status.py` shows where you were.

---

## 13. Development guidelines

The full guide is [CONTRIBUTING.md](CONTRIBUTING.md). In short:

- **Git holds code only.** Never commit data, weights, results, caches, `local_config.json` or tokens (`.gitignore` blocks them).
- **Branches and commits:** work on a feature branch (`feature/...`, `fix/...`, `docs/...`), make small commits with imperative summaries,
  open a pull request using the template, merge when the tests pass. Create a `main` branch for stable releases (the only branch right now
  is `claude/laughing-feynman-fymle4`).
- **Tests:** `cd xoftr && python -m pytest -q` must pass; add a test with every new model, variant or step.
- **Adding a model or variant:** update the allowed values in `wildfire/common.py`, the model in `wildfire/model.py`, the variant list in
  `wildfire/study.py`, the tests, and the README tables.
- **Notebook hygiene:** clear all outputs before committing `xoftr/xoftr_pipeline.ipynb`; never put tokens in cells. For a private
  fork, pass a token only at clone time and do not store it in the remote URL.
- **Documentation:** update this README and the step docstrings whenever commands or behaviour change.

---

## 14. FAQ

**Should the data audit be done for every run?** No. The audit (step 1) fingerprints all 3,978 dataset files, so run it **once per
dataset copy or version**. Its result is saved in `<results>/manifests/` with paths relative to the dataset folder and is reused
automatically on later runs, after a Colab reset, and on another machine that has the same dataset. Rerun it with `--force` only if the
dataset files change or you replace the dataset. If the saved audit points at a dataset that is not reachable, the pipeline stops and asks
you to run step 1 again.

**Do I have to repeat matching and alignment for every run?** No. Matches are saved on Drive (`match_cache/`) and the aligned cache is
rebuilt from them; segmentation runs reuse the aligned inputs. Only a change to the alignment settings, XoFTR weights or images creates a
new set.

**Should I read the dataset from Drive or copy it to the local disk?** Drive (the default) means nothing to copy and the same files on
every machine; images are read through the Drive mount, which is slower. `--data-mode local` copies once per Colab session for faster reads.

**Can I run the pipeline on a laptop without a GPU?** You can run the tests and tiny checks. The real study needs a GPU; use Colab and keep
the laptop for development.

**Why is the baseline RGB-only?** It shows what the RGB image alone achieves, so every gain from thermal and alignment is measured against it.

**Why validation mIoU for choices and not test?** Choosing on test scores would leak the held-out site into the model selection and
overstate generalisation.

---

## 15. Troubleshooting

| Symptom | What to do |
|---|---|
| `No such file ... steps/00_make_config.py` | your clone is old: `git pull` in the repo folder (or reclone) |
| `weights_xoftr_640.ckpt is missing` | copy it into `xoftr/weights/` (section 3.3). Without it, XoFTR steps are skipped and logged |
| `[missing] ... manifest ...` | run step 1 for that split (no saved audit, or the dataset is not at the audited location) |
| `Earlier step(s) not finished` | run the steps in order, or pass `--allow-skip` knowingly |
| a fine-tuned variant is skipped | run step 3 for that split first |
| `Run directory has a different configuration` | settings changed mid-study: restore them or use a new `--results-name` |
| CUDA out of memory | rerun step 0 with a smaller `--batch-size` (MiT-B2 runs use half of it) and rerun the step |
| `CUDA is unavailable` | select a GPU runtime in Colab, or `--device cpu` for tiny checks |
| Hugging Face download fails in `bootstrap.py` | rerun; weights come from `nvidia/mit-b0` and `nvidia/mit-b2` |
| slow steps with data on Drive | expected; use `--data-mode local` to copy the data once per session |
| Drive quota full | free space or move the workspace; `--save-predictions` and many variants use the most |
| data-loader errors on Windows | set `num_workers` to 0 in `local_config.json` |
| an experiment failed | see `<results>/ablation_errors.csv` (run, stage, reason); the study continues past a failed experiment |
| Colab disconnected | see section 12 |

---

## 16. Limitations

- Only synthetic-data CPU tests have been run (section 1). Expect environment-specific fixes on the first real run.
- HotSight's thermal is low-resolution, colourised and non-radiometric, so grayscale conversion is not a temperature. Labels describe
  combustion state and were drawn on the RGB frames.
- HotSight's accompanying paper was under review and its licence not yet published when this was written. Check the dataset card before
  publishing results or redistributing anything derived from it.
- The dataset's homographies are approximate; agreement of XoFTR with them is not ground-truth accuracy, and XoFTR fine-tuning adapts the
  matcher to the domain rather than proving better alignment. Smoke removes RGB texture where fire is, so matching can fail on the hardest
  frames; the fallback variants exist for that reason.
- `cmx_gated` is an extension of CMX and not a reproduction of published numbers. MiT-B0/B2 with a SegFormer decoder is a sound baseline,
  not a claimed state of the art for this dataset; no published benchmark for HotSight was available to compare against.
- One seed per experiment; with 951 labelled images and a held-out-site test, run-to-run variation can exceed small differences.
- Detection is derived from the masks and frame-level F1 is not object-detection AP.
- Not included: GAN-based pre-processing, pseudo-label training (HotSight's `PseudoDataset10s`), Sigma / Mask2Former / DINOv2 variants,
  XoFTR fine-tuning beyond homography supervision, and real-time or video operation.

---

## 17. Credits and licences

- **HotSight** dataset: https://huggingface.co/datasets/hotsightdataset/HotSight (licence pending at the time of writing).
- **XoFTR**: https://github.com/OnderT/XoFTR (Apache-2.0; model code vendored in `xoftr/vendor/xoftr`; the checkpoint is not in this repository).
- **CMX**: https://github.com/huaaaliu/RGBX_Semantic_Segmentation (MIT; modules vendored in `xoftr/vendor/cmx`).
- **MiT / SegFormer** ImageNet weights: https://huggingface.co/nvidia/mit-b0 and https://huggingface.co/nvidia/mit-b2 (downloaded by
  `bootstrap.py`; see their model cards for terms).
- What was vendored and modified: `xoftr/THIRD_PARTY.md`. What was verified: `xoftr/VERIFICATION.md`.
- **This repository's own licence has not been chosen yet.** Add a `LICENSE` file before sharing the code publicly.
