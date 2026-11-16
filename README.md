# RGB-Thermal Wildfire Segmentation on HotSight

XoFTR cross-modal alignment, CMX-style RGB-thermal fusion and SegFormer (MiT) segmentation, built as a step-by-step research
pipeline that runs in Google Colab and can be developed on any laptop.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jaideep3020/WILDFIRE-DETECTION-SYSTEM/blob/claude/laughing-feynman-fymle4/xoftr/xoftr_pipeline.ipynb)

> **Status.** The code is checked only on small synthetic data on CPU (20 tests: 19 pass, 1 needs the real XoFTR checkpoint).
> It has **not** been run on a GPU, on the real HotSight data, or against Google Drive, and **this repository contains no results**.
> Start with the [quick test](#10-quick-start). Open items: no `LICENSE` file yet; results are published on separate branches (see section 8).

## Table of contents

1. [Overview](#1-overview) | 2. [Pipeline Architecture](#2-pipeline-architecture) | 3. [Repository Structure](#3-repository-structure) |
4. [Data](#4-data) | 5. [Models](#5-models) | 6. [Hyperparameters](#6-hyperparameters) | 7. [Training and Evaluation Setup](#7-training-and-evaluation-setup) |
8. [Results](#8-results) | 9. [Installation](#9-installation) | 10. [Quick Start](#10-quick-start) | 11. [Usage](#11-usage) |
12. [Configuration](#12-configuration) | 13. [Reproducibility](#13-reproducibility) | 14. [Testing and Code Quality](#14-testing-and-code-quality) |
15. [Troubleshooting and FAQ](#15-troubleshooting-and-faq) | 16. [Roadmap and Known Limitations](#16-roadmap-and-known-limitations) |
20. [References](#20-references)

---

## 1. Overview

**Problem.** Drone dual cameras record a visible (RGB) and a thermal image of the same scene. Smoke, darkness or occlusion degrade RGB;
thermal shows heat but is low-resolution and sits at a different position and field of view. The project tests whether
**aligning the thermal image to RGB and fusing the two** improves pixel-level segmentation of fire on a burn site the model has not seen.

**Approach.**
1. Align each thermal image to its RGB image with **XoFTR** (pretrained or fine-tuned on this domain), producing a homography and a warped thermal image.
2. Segment with **MiT** transformer encoders and a **SegFormer MLP decoder**, comparing RGB-only, thermal-only, early (stacked-input), CMX feature fusion and a gated CMX variant.
3. Compare every variant with an RGB-only baseline in an ablation study; choose settings on a validation split; report on a held-out burn site.

**Outcome.** A set of separate step scripts that audit the data, produce matching pairs and pre-processed inputs, fine-tune XoFTR, run the
ablations, save masks and overlays, and write summary tables, each recording its progress. (Numerical outcomes: none yet, see [Results](#8-results).)

**Key features.** One script per stage | progress records and a status viewer | resumable training | per-image matching pairs and
pre-processed inputs saved | portable dataset audit | robustness tests (synthetic fog, smoke, darkness, blur, thermal off) | Colab notebook with one cell per step.

---

## 2. Pipeline Architecture

```mermaid
flowchart TD
    DS[("HotSight Data/")] --> S1["01_data.py: audit"]
    S1 --> S2["02_match_pairs.py: XoFTR matches"]
    S1 --> S3["03_finetune_xoftr.py"]
    S3 --> S4["04_registration_study.py"]
    S2 --> AL[("aligned inputs + preprocessed/")]
    S4 --> AL
    AL --> S5["05_train.py / 10-14 ablations"]
    S5 --> S6["06_evaluate.py / 15_final_runs.py"]
    S5 --> S7["07_robustness.py / 16_final_robustness.py"]
    S6 --> S17["17_report.py"]
    S7 --> S17
    S17 --> OUT[("ablation_summary.csv, FINAL_RESULTS.md")]
```

| # | Stage | Entry point | Input | Output | Key config |
|---|---|---|---|---|---|
| 0 | settings | `xoftr/steps/00_make_config.py` | `xoftr/config.json` | `local_config.json` | `--workspace`, `--quick` |
| 1 | audit | `xoftr/steps/01_data.py` | dataset folder | saved audit (`manifests/`) | split counts in `dataset.py:144` |
| 2 | matching pairs | `xoftr/steps/02_match_pairs.py` | audit, XoFTR checkpoint | `match_cache/`, `matching_pairs/`, `preprocessed/` | `registration.*` |
| 3 | XoFTR fine-tuning | `xoftr/steps/03_finetune_xoftr.py` | audit, checkpoint | `xoftr_finetune_<split>/` | `xoftr_finetune.*` |
| 4 | alignment study | `xoftr/steps/04_registration_study.py` | matches, checkpoints | `registration_summary.csv` | `registration.*` |
| 5-7 | one model | `xoftr/steps/05_train.py`, `06_evaluate.py`, `07_robustness.py` | aligned inputs | run folder, metrics | `model.*`, `training.*` |
| 10-14 | baseline + ablations | `xoftr/steps/10_baseline.py` ... `14_ablation_regularization.py` | aligned inputs | run folders, `ablation_state.json` | variants in `study.py` |
| 15-17 | final, robustness, report | `xoftr/steps/15_final_runs.py`, `16_final_robustness.py`, `17_report.py` | `ablation_state.json` | masks, overlays, tables | `--split` |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 3. Repository Structure

```text
README.md  CONTRIBUTING.md
requirements.txt  pytest.ini     root-level shortcuts: `pip install -r requirements.txt` and `python -m pytest` work from here
.gitignore  .gitattributes       keep data/weights/results out of git; consistent line endings on Windows/macOS/Linux
.github/                 CI workflow (tests.yml) and pull request template
docs/                    ARCHITECTURE.md, HYPERPARAMETERS.md, USAGE.md, FACTS_LEDGER.md; 01_/02_ are early design notes (partly outdated)
xoftr/
  xoftr_pipeline.ipynb   Colab notebook, one cell per step
  steps/                 00-07 single-purpose steps, 10-18 ablation, final, report and export steps
  check_setup.py         checks Python, packages, GPU, weights, dataset and free disk space, and says how to fix problems
  status.py  run_all.py  bootstrap.py  run.py (legacy)
  config.json            defaults; step 0 writes local_config.json
  requirements.txt  pytest.ini  THIRD_PARTY.md  VERIFICATION.md
  wildfire/              library: dataset, registration, xoftr_finetune, model, train, inference, evaluate, metrics,
                         study, progress, match_export, preprocess_export, weights, anomaly, common
  vendor/xoftr  vendor/cmx   third-party model code (Apache-2.0 / MIT)
  tests/test_pipeline.py automated tests
  weights/               created at run time, git-ignored
```

---

## 4. Data

**Dataset:** HotSight, [hotsightdataset/HotSight](https://huggingface.co/datasets/hotsightdataset/HotSight) (the original labelled `Data/` folder, not the preview files).
The facts in this table come from the dataset card, not from files in this repository; the split counts are checked in code.

| Item | Value |
|---|---|
| Content | 951 hand-labelled RGB-thermal frame pairs from two prescribed burns: Canopy (496) and Graminoid (455) |
| RGB | 2688 x 1512 PNG |
| Thermal | 640 x 360 colourised PNG, upscaled on board from a 160 x 120 sensor, not radiometric |
| Labels | ASCII digits per pixel: 1 Active, 2 Smoldering, 3 Warm, 4 Background, 5 Unknown (Unknown is a scored class) |
| Alignment | hand-fitted IR-to-RGB homography per frame range (`homography.json`) |
| Splits (official CSVs) | graminoid-out 427 / 69 / 455 and canopy-out 406 / 49 / 496 (train / val / test); verified in `xoftr/wildfire/dataset.py:144` |
| Licence | pending according to the dataset card; check before redistributing |

**Expected layout** (in the workspace folder):

```text
<workspace>/
  HotSightDataset/Data/   samples.csv, splits_graminoid.csv, splits_canopy.csv, Canopy/..., Graminoid/...
  weights_xoftr_640.ckpt  XoFTR checkpoint (not in this repo)
  results/                created by the pipeline
```

**Processing** (all in `xoftr/wildfire/`): strict mask decoding, recovered thermal frames used where present, thermal warped into the RGB
frame at 1344 x 756 with a valid mask, ImageNet normalisation. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/HYPERPARAMETERS.md](docs/HYPERPARAMETERS.md).

---

## 5. Models

| Model | Role | Library | Source | Params (instantiated) | Defined in |
|---|---|---|---|---|---|
| MiT-B0 | encoder | PyTorch, timm | ImageNet weights from `nvidia/mit-b0`, converted by `weights.py` | 11,192,013 (dual-branch model + decoder) | `xoftr/vendor/cmx/encoders/dual_segformer.py:473` |
| MiT-B2 | encoder | PyTorch, timm | `nvidia/mit-b2` | 65,511,821 | `dual_segformer.py:489` |
| SegFormer MLP decoder | 5-class head | PyTorch | trained from scratch | included above | `xoftr/vendor/cmx/decoders/MLPDecoder.py:22` |
| CMX rectification + fusion | RGB-thermal fusion | PyTorch | vendored CMX code; modules trained from scratch | included above | `xoftr/vendor/cmx/net_utils.py` |
| XoFTR | RGB-thermal matcher | PyTorch | user-supplied `weights_xoftr_640.ckpt`; optional fine-tuning | TODO: not computed | `xoftr/vendor/xoftr/src/xoftr/xoftr.py`, `xoftr/wildfire/xoftr_finetune.py` |

Fusion variants (all in `xoftr/wildfire/model.py`): `rgb`, `thermal`, `early` (7-channel stack, 11,203,021 / 65,533,837 parameters),
`cmx` (official CMX modules), `cmx_gated` (CMX with validity/reliability gating; an extension, not a published CMX result). The counts above are
computed by importing the models with `pretrained=False`; every variant except `early` instantiates both branches.
CMX fusion attention heads follow the encoder per stage ([1, 2, 5, 8]).

---

## 6. Hyperparameters

The full table with the source file and line of every value is in **[docs/HYPERPARAMETERS.md](docs/HYPERPARAMETERS.md)**. All values are code/config defaults (no reported runs exist).

| Group | Key values (source) |
|---|---|
| Optimisation | AdamW, lr 6e-5, weight decay 0.01, cosine schedule, AMP, gradient clip 1.0 (`config.json:46-52`, `train.py:67-70`) |
| Loss | class-weighted cross-entropy + 0.5 x Dice; weights 1/sqrt(frequency) clipped to [0.2, 5] (`model.py:122-133`, `train.py:25-30`) |
| Schedule | 40 epochs, batch 8 (MiT-B2 variants: half), early stopping after 8 epochs, seed 42 (`config.json:2,46-55`) |
| Data | working size 1344 x 756, crops 512 x 512 (4 per image per epoch, half centred on fire), tile stride 384 (`config.json:30-34`) |
| Augmentation | flips 0.5; RGB fog/dark/blur 0.25; thermal dropout 0.15 (`config.json:53-54`, `dataset.py:276-284`) |
| Alignment | XoFTR input 640 px, MAGSAC++ threshold 6 px, gate 12 matches / 10 inliers / ratio 0.25, sync gap 0.1 s (`config.json:16-27`) |
| XoFTR fine-tuning | 8 epochs, batch 4, lr 2e-5, 2 frozen-backbone epochs, 360 x 640 inputs, warp jitter 8% (`config.json:73-78`, `xoftr_finetune.py:29-31`) |

---

## 7. Training and Evaluation Setup

- **Split protocol.** Train on the training split, select on validation (whole flight blocks), test once on the held-out burn site. The ablation uses graminoid-out; final runs use both official splits.
- **Training.** Random 512 x 512 crops of the working-resolution image, 4 per image per epoch; validation each epoch by tiled prediction of the whole validation split; best-mIoU checkpoint kept; full state (model, optimiser, scheduler, scaler, random generators) saved every epoch for resuming.
- **Inference.** Sliding 512 x 512 tiles, stride 384, averaged softmax; resized bilinearly to the original 2688 x 1512 grid; argmax.
- **Metrics.** Per-class IoU, mIoU, macro-F1/Dice, pixel accuracy, precision/recall, confusion matrix (rows = true class), footprint-restricted scores (the region the thermal camera sees), approximate precision-recall curves (1000 bins), frame-level detection F1 (not object-detection AP). Active and Smoldering IoU are the key columns. Defined in `xoftr/wildfire/metrics.py`, `evaluate.py`.
- **Detection.** Derived from the masks: connected components (8-connectivity) of Active/Smoldering above 16 pixels give boxes, centroids and mean probabilities (`regions.json`); thresholds are chosen on validation (maximum pixel F1).
- **Robustness.** Synthetic fog (3 levels), smoke (3), darkness (2), blur (2) on RGB, and thermal off, with alignment fixed (`study.py:23-24`).
- **Hardware.** Colab L4 GPU is the intended target; training time and memory are **TODO (not measured)**.

---

## 8. Results

One summary table: the final model and the baseline on each held-out site (RGB-only MiT-B0 is the baseline; see
`ABLATION_REPORT.md`, written by step 17, for how every variant differs). It is **generated from your real results** by
`steps/18_export_results.py` and committed with them; until you run it, the table below is an empty placeholder (this repository
contained no results when this section was written).

<!-- RESULTS:START -->
| Run | Split | Role | Model | Encoder | Alignment | Val mIoU | Test mIoU | Test macro-F1 | Active IoU | Smoldering IoU | Δ test mIoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `graminoid_rgb_provided_b0_color` | graminoid | baseline | rgb | MiT-B0 | none (RGB-only) | 0.2984 | 0.2704 | 0.4145 | 0.3115 | 0.1080 | +0.0000 |
| `graminoid_cmx_gated_provided_b0_gray_clahe` | graminoid | final | cmx_gated | MiT-B0 | provided | 0.3496 | 0.2930 | 0.4434 | 0.3137 | 0.2530 | +0.0226 |

Source: `published_results/results_quicktest/ablation_summary.csv` (full numbers) and `published_results/results_quicktest/ABLATION_REPORT.md` (the baseline and every ablation explained). Exported 2026-11-16 21:47:34 from commit `f731945`; single runs (one seed each), differences may be noise.
<!-- RESULTS:END -->

Only numbers are published (no segmentation masks or images). How to publish: [section 11](#publishing-results-to-github-step-18).

---

## 9. Installation

**Prerequisites.** Git; Python 3.10 or newer (tested here on 3.13; CI uses 3.11); PyTorch and torchvision (installed separately); internet access (clone, Hugging Face weights);
a CUDA GPU for real runs (Colab L4 intended). The HotSight `Data/` folder (about 12 GB per the dataset card) and `weights_xoftr_640.ckpt` in a workspace folder.

**Colab:**

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM
%cd /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM/xoftr
WORKSPACE = "/content/drive/MyDrive/<your-folder>"   # holds HotSightDataset/ and weights_xoftr_640.ckpt
!mkdir -p weights && cp {WORKSPACE}/weights_xoftr_640.ckpt weights/
!python bootstrap.py
```

**Laptop (Linux/macOS shown; Windows: `.venv\Scripts\Activate.ps1`):**

```bash
git clone https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git
cd WILDFIRE-DETECTION-SYSTEM
python -m venv .venv && source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build from pytorch.org
pip install -r requirements.txt
python xoftr/check_setup.py --workspace workspace      # shows what is ready and how to fix what is not
python -m pytest -q                                    # runs from the repository root
```

(GitHub's default branch is the code branch, so a plain `git clone` is enough.) A fresh clone is about a few MB: data, weights and results are not in git.
Real steps run from the `xoftr/` folder (`cd xoftr`).

**Verify.** `python xoftr/check_setup.py` prints `[ok]`, `[warn]` or `[fail]` per item with a fix line; `bootstrap.py` leaves `weights/mit_b0_imagenet.pth` and
`weights/mit_b2_imagenet.pth`; `python -m pytest -q` should report `19 passed, 1 skipped` (the skipped test needs `weights/weights_xoftr_640.ckpt`).
Without a GPU you can run the tests and tiny checks only.

---

## 10. Quick Start

The quick test uses 1 epoch, two models, one alignment variant and the graminoid site; results go to `results_quicktest/`. Its scores are meaningless; it only checks that every step runs.
After section 9 (Colab shown; on a laptop drop the `!`):

```python
!python steps/00_make_config.py --quick --workspace {WORKSPACE}
!python run_all.py --quick
!python status.py
```

`run_all.py` runs steps 1-4 and 10-17 in order and stops at the first failure; each step is also a separate script (section 11).
A clean run leaves `ablation_summary.csv` in `<workspace>/results_quicktest/` and no `ablation_errors.csv`. This sequence has not yet been run on real data.

---

## 11. Usage

Run from `xoftr/`; prefix with `!` in Colab. `--split` accepts `graminoid`, `canopy` or `both`. Full argument tables and output locations: **[docs/USAGE.md](docs/USAGE.md)**.

```python
!python steps/00_make_config.py --workspace {WORKSPACE}        # add --quick for the reduced run
!python steps/01_data.py --split both                          # audit once per dataset
!python steps/02_match_pairs.py --split both                   # matching pairs for every image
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
!python steps/18_export_results.py                            # values only, into published_results/; fills the README results table
!python status.py
```

| Step | What to check afterwards | Output location (in `<workspace>/results/`) |
|---|---|---|
| 1 | printed audit shows 427/69/455 (graminoid) or 406/49/496 (canopy) | `manifests/` |
| 2 | open some `matches.jpg` (green: fits the homography, orange: does not) | `matching_pairs/<signature>/<image>/`, `preprocessed/<signature>/<image>/` |
| 3 | `history.csv`; `selected=True` marks the kept epoch (epoch 0 = pretrained) | `xoftr_finetune_<split>/` |
| 4 | one row per variant | `registration_summary.csv` |
| 10-14 | `history.csv` per run; winners in `ablation_state.json` | `<run>/`, `ablation_summary.csv` |
| 15 | open some `overlay.jpg` | `<run>/evaluation/test/predictions/<image>/` |
| 16 | rows for fog, smoke, dark, blur, thermal_off | `robustness_summary.csv` |

### Publishing results to GitHub (step 18)

Do **not** commit the whole results folder: checkpoints can exceed GitHub's 100 MB per-file limit and thousands of images bloat the repo.
Step 18 copies **only values** (CSV, JSON, Markdown: summary tables, metrics, histories, progress, and `ABLATION_REPORT.md`, which explains the
baseline and how every ablation variant differs) into `published_results/<results folder>/`, and writes the single results table of
[section 8](#8-results) into this README. It never copies segmentation masks, overlays or other images, checkpoints or matches
(`--dry-run` lists what would be copied; `--max-file-mb` skips large files). Then commit and push from the repository folder (Colab shown):

```python
%cd /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM/xoftr
!python steps/18_export_results.py
%cd ..
!git config user.name "<your name>"
!git config user.email "<your email>"
!git switch -c results/<results-folder-name>
!git add published_results README.md
!git commit -m "Add results"
from getpass import getpass
token = getpass("GitHub token (not stored)")
!git push https://x-access-token:{token}@github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git results/<results-folder-name>
```

Create the token on GitHub under Settings > Developer settings > Personal access tokens (fine-grained, this repository only, permission
Contents: read and write). Never paste a token into a notebook cell's text, a file or a chat; the `getpass` prompt keeps it out of the notebook.
Open a pull request from the `results/...` branch if you want the results merged into the main code branch.

Single experiments: `steps/05_train.py`, `06_evaluate.py`, `07_robustness.py` (for example `--model cmx_gated --backbone mit_b0 --registration provided`).
Ablation design: each of steps 11-14 varies one factor around the best validation result so far (baseline: RGB-only, MiT-B0); test scores are never used for choices. Steps 10-16 must use the same `--split`.

---

## 12. Configuration

`xoftr/config.json` holds defaults (groups: `registration`, `data`, `model`, `training`, `evaluation`, `exports`, `xoftr_finetune`, `anomaly`); step 0 writes your copy, `local_config.json`
(git-ignored). Override through step 0 (`--workspace`, `--epochs`, `--xoftr-epochs`, `--batch-size`, `--device`, `--data-mode`, `--cache-on-drive`) or per experiment
through the step arguments. `config.json` contains Colab-style absolute defaults (`config.json:3-5,72`) that step 0 replaces. The code reads **no environment variables**.
Keep the same settings for a results folder: resuming with a changed configuration stops with an error (`train.py`). Full key reference: [docs/HYPERPARAMETERS.md](docs/HYPERPARAMETERS.md).

---

## 13. Reproducibility

- **Seed:** 42 (`config.json:2`); each run folder stores its `config.json`. One seed per experiment; GPU kernels and mixed precision are not bit-exact.
- **Versions:** `timm==1.0.15` pinned; other packages have ranges (`xoftr/requirements.txt`). `environment.json` is written by `bootstrap.py`.
- **Code and data version:** every `progress/*.json` records the short git commit; the audit stores a content hash of every dataset file.
- **Hardware:** Colab L4 intended; no other hardware tested.
- **Headline result:** TODO (none exists). Resuming after a Colab reset: mount Drive, `git pull`, `python bootstrap.py`, rerun step 0 with the same options, rerun the interrupted step (finished work is skipped; training resumes from the last finished epoch).

---

## 14. Testing and Code Quality

```bash
cd xoftr && python -m pytest -q      # 20 tests collected; 19 pass, 1 skipped without the XoFTR checkpoint
```

Tests (`xoftr/tests/test_pipeline.py`, synthetic data, no GPU or downloads) cover: mask decoding and Unknown scoring, homography direction, tiling edges, model forward passes,
no thermal leakage when invalid, one-epoch training/resume/evaluation, the XoFTR fine-tuning ground truth and loop, matching-pair export, the portable audit, step 0, the notebook
cells, and all step scripts run in order (including refusing to run out of order and skipping finished work). The CI workflow `.github/workflows/tests.yml` runs them on CPU but **has not run on GitHub yet**.
No linter or formatter is configured (TODO). Conventions: [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 15. Troubleshooting and FAQ

| Symptom (message in code) | Cause and fix |
|---|---|
| `No such file ... steps/00_make_config.py` | old clone: `git pull` |
| `weights_xoftr_640.ckpt is missing` | copy the checkpoint to `xoftr/weights/`; XoFTR steps are skipped and logged otherwise |
| `[missing] ... manifest ...` | run `steps/01_data.py` for that split (no saved audit, or the dataset is not at the audited location) |
| `Earlier step(s) not finished` | run ablation steps in order, or `--allow-skip` |
| `Run directory has a different configuration` | settings changed mid-study; restore them or use a new results folder |
| `Official split counts changed` | the dataset differs from the revision the code expects (`dataset.py:144`) |
| `Checkpoint model or held-out split differs` / `Alarm thresholds belong to a different checkpoint` | evaluating with options different from training; use identical options |
| `Non-finite loss` | `FloatingPointError` in `train.py`; inspect inputs, lower the learning rate |
| `CUDA is unavailable` | select a GPU runtime or use `--device cpu` for tiny checks |
| an experiment failed | see `<results>/ablation_errors.csv`; the study continues past failed experiments |

**Should the data audit run for every run?** No. It fingerprints every dataset file, so run it once per dataset; the saved audit (relative paths) is reused automatically, after a Colab reset
and on another machine with the same dataset. Use `--force` only if the dataset changes.
**Repeat matching for every run?** No; raw matches are saved on Drive and the aligned cache is rebuilt from them.
**Read data from Drive or copy locally?** Drive (default) needs no copy but reads are slower; `--data-mode local` copies once per Colab session.

---

## 16. Roadmap and Known Limitations

- Evidence-based limitations: HotSight thermal is colourised and non-radiometric (grayscale is not temperature); the dataset's homographies are approximate, so XoFTR "disagreement" with them is not
  ground-truth error; one seed per experiment; detection is derived from masks and frame-level F1 is not detection AP; `cmx_gated` is an extension, not a published CMX result; no GPU or real-data run yet.
- Not implemented (planned in [docs/02_hotsight_pipeline.md](docs/02_hotsight_pipeline.md) only): GAN-based pre-processing, HotSight pseudo-label training, Sigma / Mask2Former / DINOv2 variants, real-time or video operation.
- Documentation debts: `xoftr/THIRD_PARTY.md` mentions only MiT-B0 and a ZIP distribution that no longer exists; `docs/01_pipeline_design.md` describes an earlier FLAME-based plan.

---







## 20. References

| Type | Reference | Used for | Found in |
|---|---|---|---|
| Paper | XoFTR: [arXiv 2404.09692](https://arxiv.org/abs/2404.09692) | RGB-thermal matching | `docs/01_pipeline_design.md` |
| Paper | CMX: Cross-Modal Fusion for RGB-X Semantic Segmentation with Transformers, [arXiv 2203.04838](https://arxiv.org/abs/2203.04838) | rectification and fusion modules | `docs/01_pipeline_design.md` |
| Paper | SegFormer, [arXiv 2105.15203](https://arxiv.org/abs/2105.15203) (verified by web search) | MiT encoder, MLP decoder | not in repo |
| Paper | MAGSAC++, [arXiv 1912.05909](https://arxiv.org/abs/1912.05909) (verified by web search) | homography fit (`cv2.USAC_MAGSAC`) | not in repo |
| Pretrained | [nvidia/mit-b0](https://huggingface.co/nvidia/mit-b0), [nvidia/mit-b2](https://huggingface.co/nvidia/mit-b2) | encoder initialisation | `xoftr/THIRD_PARTY.md`, `xoftr/wildfire/weights.py` |
| Dataset | [HotSight](https://huggingface.co/datasets/hotsightdataset/HotSight) | all experiments | `xoftr/THIRD_PARTY.md` |
| Codebase | [XoFTR](https://github.com/OnderT/XoFTR), [CMX](https://github.com/huaaaliu/RGBX_Semantic_Segmentation) | vendored in `xoftr/vendor/` | `xoftr/THIRD_PARTY.md` |
| Libraries | PyTorch, torchvision, timm, OpenCV, NumPy, Hugging Face Hub, einops, yacs, tqdm, matplotlib, pytest | | `xoftr/requirements.txt` |



---


