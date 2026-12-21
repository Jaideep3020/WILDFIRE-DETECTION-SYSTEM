# RGB-Thermal Wildfire Segmentation on HotSight

XoFTR cross-modal alignment, CMX-style RGB-thermal fusion and SegFormer (MiT) segmentation, built as a step-by-step research
pipeline that runs in Google Colab and can be developed on any laptop.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jaideep3020/WILDFIRE-DETECTION-SYSTEM/blob/main/xoftr/xoftr_pipeline.ipynb)

> **Status (preliminary results).** Every experiment uses only the **HotSight** dataset, trains on the Canopy burn site and
> tests on the held-out Graminoid site, with one random seed.
>
> | Study | What it tested | Outcome |
> |---|---|---|
> | A1 | Vanilla baseline | Test Active recall about 0.38–0.40 |
> | A2 | Smoke-aware fusion | Did not beat the RGB reference |
> | Phase 0 | Measurement, no training | Found where recall is lost |
> | A3 | Recall training recipe | Helps: validation recall +0.046 clean, +0.040 under smoke |
> | A4 | Phase 2 fusion | Implemented and tested, **not trained yet** |
>
> Results: [section 11](#11-results). Method and parameters: [section 8](#8-methodology). Course report (IEEE format, 8 pages):
> [`deliverables/report/Final_Report_CSD361.pdf`](deliverables/report/Final_Report_CSD361.pdf). No `LICENSE` file exists yet.

## Repository at a glance

| Folder | What is in it | Start with |
|---|---|---|
| [`xoftr/`](xoftr/README.md) | **All the code**: pipeline steps, the `wildfire` library, ablation studies, tests, Colab notebook | [`xoftr/README.md`](xoftr/README.md) |
| [`xoftr/steps/`](xoftr/steps/README.md) | The pipeline, one script per stage (00–18) | [`xoftr/steps/README.md`](xoftr/steps/README.md) |
| [`xoftr/wildfire/`](xoftr/wildfire/README.md) | The library: data, XoFTR alignment, model, training, evaluation | [`xoftr/wildfire/README.md`](xoftr/wildfire/README.md) |
| [`xoftr/ablations/`](xoftr/ablations/README.md) | Step-by-step studies A1–A4 with their results | [`xoftr/ablations/README.md`](xoftr/ablations/README.md) |
| [`docs/`](docs/README.md) | Architecture, usage, every hyperparameter, Windows setup | [`docs/README.md`](docs/README.md) |
| [`published_results/`](published_results/README.md) | Numbers-only result exports | [`published_results/README.md`](published_results/README.md) |
| [`deliverables/`](deliverables/README.md) | Final report, slide deck, submission guide | [`deliverables/README.md`](deliverables/README.md) |

**Start here:** to understand the project read sections [1](#1-overview), [8](#8-methodology) and [11](#11-results); to run it, follow [4](#4-setup) and
[7.1](#71-quick-test-run-this-first); for the hand-in, open [`deliverables/`](deliverables/README.md). Not in git: the HotSight dataset, model weights, full
results and caches ([section 3](#3-repository-structure-and-git-workflow)).

## Contents

1. [Overview](#1-overview)
2. [Where do I find what? (quick navigation)](#2-where-do-i-find-what)
3. [Repository structure and git workflow](#3-repository-structure-and-git-workflow)
4. [Setup](#4-setup)
5. [Data](#5-data)
6. [Pipeline architecture](#6-pipeline-architecture)
7. [Running the pipeline](#7-running-the-pipeline)
8. [Methodology](#8-methodology)
9. [Experiments: the baseline and the ablation study](#9-experiments-the-baseline-and-the-ablation-study)
10. [Validation, testing and evaluation](#10-validation-testing-and-evaluation)
11. [Results](#11-results)
12. [Publishing results to GitHub](#12-publishing-results-to-github)
13. [Outputs and configuration](#13-outputs-and-configuration)
14. [Reproducibility](#14-reproducibility)
15. [Troubleshooting and FAQ](#15-troubleshooting-and-faq)
16. [Limitations and roadmap](#16-limitations-and-roadmap)
17. [References](#17-references)

---

## 1. Overview

**Problem.** Drone dual cameras record a visible (RGB) and a thermal image of the same scene. Smoke, darkness or occlusion degrade RGB;
thermal shows heat but is low-resolution and sits at a different position and field of view. The project tests whether
**aligning the thermal image to RGB and fusing the two** improves pixel-level segmentation of fire on a burn site the model has not seen.

**Research goal.** Detect active wildfire (and smoke-hidden fire) with **higher pixel recall**, robustly under smoke, using RGB,
thermal aligned by XoFTR, and the HotSight dataset. Active-fire recall is the main metric, always reported next to precision.

**Approach.**
1. **Align** each thermal image to its RGB image with **XoFTR** (pretrained or fine-tuned on this domain), producing a homography and a warped thermal image.
2. **Segment** with **MiT** transformer encoders and a **SegFormer MLP decoder**, comparing RGB-only, thermal-only, early (stacked-input), CMX feature fusion and a gated CMX variant.
3. **Compare** every variant with an RGB-only baseline in an ablation study; choose settings on a validation split; report on a held-out burn site.
4. **Stress-test** under synthetic smoke (fractal smoke generator, four density levels) and darkness, and decide every step on validation only.

**Methodology flow (step-by-step studies, `xoftr/ablations/`).** Each box is one study; arrows show what is carried forward.

```mermaid
flowchart LR
    D[("HotSight Data/<br/>951 RGB-thermal pairs")] --> P["Preparation<br/>audit, XoFTR alignment<br/>(pooled, manual fallback)"]
    P --> A1["A1 baseline<br/>RGB vs RGB+thermal (stacked)<br/>test recall 0.38 / 0.40"]
    A1 --> A2["A2 smoke-aware fusion<br/>CLAHE, smoke training,<br/>visibility-gated CMX"]
    A2 -->|"claim not met:<br/>gate ignores smoke map"| P0["Phase 0 measurement<br/>thresholds, scale, per-clip<br/>(no training)"]
    P0 --> A3["A3 recall recipe (RGB)<br/>focal-Tversky, scale 0.4-1.4,<br/>30 epochs, EMA: HELPS"]
    A3 --> TC["Thermal-only check<br/>heat representation<br/>val AP 0.198: continue"]
    TC --> A4["A4 Phase 2 fusion<br/>modality dropout, thermal aux loss,<br/>no leak, smoke-aware gate<br/>(not trained yet)"]
```

**What the repository gives you.**

| Capability | How |
|---|---|
| One script per stage, each saving results and progress | `xoftr/steps/` (section 7) |
| See what has run and what to run next | `python status.py` |
| Resumable training and safe reruns | finished work is skipped; training resumes from the last finished epoch |
| Matching pairs and pre-processed inputs for every image | saved to the results folder (section 13) |
| Baseline and ablation comparisons with explanations | `ABLATION_REPORT.md` (section 9) |
| Robustness tests | synthetic fog, smoke, darkness, blur, thermal off |
| A check that a new machine is ready | `python xoftr/check_setup.py` |
| Publishing only the numbers to GitHub | step 18 (section 12) |
| Colab notebook, one cell per step | `xoftr/xoftr_pipeline.ipynb` |

---

## 2. Where do I find what?

| I want to... | Go to |
|---|---|
| set up Colab | [4.3](#43-google-colab) |
| set up a laptop or workstation (including a smaller GPU) | [4.4](#44-laptop-or-workstation) |
| run a quick check that everything works | [7.1](#71-quick-test-run-this-first) |
| run the full study | [7.2](#72-full-study) |
| see every script, option and output | [7.3](#73-step-reference) and [docs/USAGE.md](docs/USAGE.md) |
| understand the models, sizes and training | [8](#8-methodology) and [docs/HYPERPARAMETERS.md](docs/HYPERPARAMETERS.md) |
| understand the baseline and how each ablation differs | [9](#9-experiments-the-baseline-and-the-ablation-study) |
| read how results are validated, tested and evaluated | [10](#10-validation-testing-and-evaluation) |
| see the results | [11](#11-results) |
| read the course report (IEEE format) and see which command produced each table | [deliverables/report/Final_Report_CSD361.pdf](deliverables/report/Final_Report_CSD361.pdf), [deliverables/SUBMISSION.md](deliverables/SUBMISSION.md) |
| see the slide deck and presenter notes | [deliverables/presentation/](deliverables/presentation/PRESENTER_GUIDE.md) |
| find which file does what in the code | [xoftr/README.md](xoftr/README.md), [xoftr/wildfire/README.md](xoftr/wildfire/README.md), [xoftr/steps/README.md](xoftr/steps/README.md) |
| see the study flow, the parameters of each study and the dataset used | [1](#1-overview), [8.8](#88-study-settings-and-parameters-xoftrablations), [5](#5-data) |
| understand why recall is low and what is planned | [11.4](#114-phase-0-why-recall-is-low), [RECALL_PLAN.md](xoftr/ablations/RECALL_PLAN.md) |
| push results to GitHub | [12](#12-publishing-results-to-github) |
| fix an error | [15](#15-troubleshooting-and-faq) |
| understand the code layout | [3](#3-repository-structure-and-git-workflow) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |

---

## 3. Repository structure and git workflow

```text
README.md  CONTRIBUTING.md
requirements.txt  pytest.ini     root shortcuts: `pip install -r requirements.txt` and `python -m pytest` work from here
.gitignore  .gitattributes       keep data/weights/results out of git; consistent line endings on Windows/macOS/Linux
.github/                 CI workflow (tests.yml) and pull request template

docs/                    how the project works
  ARCHITECTURE.md        how the code is organised
  USAGE.md               every script, option and output
  HYPERPARAMETERS.md     every setting with its source line
  LOCAL_WINDOWS_SETUP.md laptop setup on Windows
  FACTS_LEDGER.md        facts the README was written from
  archive/               early design notes (01_, 02_), partly outdated

xoftr/                   ALL CODE (pipeline, library, studies, tests)
  xoftr_pipeline.ipynb   Colab notebook, one cell per step
  steps/                 00-07 single-purpose steps; 10-17 baseline, ablations, final runs, robustness, report; 18 export
  wildfire/              the library: dataset, registration, xoftr_finetune, model, train, inference, evaluate, metrics,
                         study, progress, match_export, preprocess_export, weights, anomaly, common
  ablations/             step-by-step studies: A1_baseline/, A2_smoke_aware_fusion/, A3_recall_recipe/, A4_phase2_fusion/,
                         phase0_measure.py, phase2_thermal_check.py, RECALL_PLAN.md (research plan for recall)
  vendor/xoftr  vendor/cmx   third-party model code (Apache-2.0 / MIT)
  tests/                 automated tests
  config.json            defaults; step 0 writes local_config.json (git-ignored)
  check_setup.py  status.py  run_all.py  bootstrap.py  run.py (legacy single-run entry point)
  requirements.txt  pytest.ini  THIRD_PARTY.md  VERIFICATION.md
  weights/               pretrained weights, downloaded at run time; git-ignored

published_results/       values-only results exported by step 18

deliverables/            what was handed in
  SUBMISSION.md          maps each table and figure of the report to the command and result file behind it
  report/                course report: Final_Report_CSD361.pdf/.docx, paper.tex (IEEE), figures/, make_figures.py, numbers.json
  presentation/          slide deck (.pptx), PRESENTER_GUIDE.md, GAMMA_PASTE.md, images/
```

Not in git (kept next to the repository on a local machine): the HotSight dataset, model weights and checkpoints,
full result folders and caches. On Colab they live on Google Drive; locally their paths are set in `xoftr/local_config.json`.

**What is in git and what is not.** Git holds code and documentation only (a fresh clone is about a megabyte of files). The HotSight dataset, model
weights and checkpoints, caches, `local_config.json` and the full results folder are **not** in git (`.gitignore`). Results are published as numbers
only, in `published_results/` (section 12).

**Branches.** GitHub's default branch is `main`, so a plain `git clone` gets the code. Results are
pushed on separate `results/...` branches and merged by pull request. Contribution conventions are in [CONTRIBUTING.md](CONTRIBUTING.md):
feature branches, small commits, tests must pass before pushing, nothing secret or large in git.

---

## 4. Setup

For a local Windows setup and folder layout, see [the Windows guide](docs/LOCAL_WINDOWS_SETUP.md).

### 4.1 What you need

| Need | Details |
|---|---|
| Git, Python | Python 3.10 or newer (tested on 3.13; the CI workflow uses 3.11) |
| PyTorch + torchvision | installed separately: CUDA build for a GPU, CPU build for tests only |
| GPU | an NVIDIA CUDA GPU for real runs. Defaults were written for a 24 GB GPU (Colab L4); smaller GPUs need smaller batches ([4.4](#44-laptop-or-workstation)). Without a GPU you can run tests and tiny checks only |
| Internet | to clone and to download the MiT encoder weights from Hugging Face |
| Dataset | HotSight original labelled `Data/` folder (about 12 GB) |
| XoFTR checkpoint | `weights_xoftr_640.ckpt` (about 42 MB), the 640 version (HotSight's thermal image is 640 x 360, so the 840 version adds cost, not detail) |
| Disk | results (matches, checkpoints, masks) can need tens of GB; saving masks for every variant is roughly 1 GB per variant (an estimate). `check_setup.py` warns when space is low |

### 4.2 Workspace folder layout

All scripts read the dataset and checkpoint from one **workspace folder** and write results inside it (on Colab a Drive folder; on a laptop any folder, default `./workspace`):

```text
<workspace>/
  HotSightDataset/Data/   samples.csv, splits_graminoid.csv, splits_canopy.csv, Canopy/..., Graminoid/...
  weights_xoftr_640.ckpt  XoFTR checkpoint (not in this repo; from https://github.com/OnderT/XoFTR)
  results/                created by the pipeline (results_quicktest/ for the quick test)
  cache/                  aligned-input cache, only if kept outside the Colab disk
```

Download the dataset with `hf download hotsightdataset/HotSight --repo-type dataset --local-dir HotSightDataset --include "Data/*"` (the original `Data/` folder, not the preview files).

### 4.3 Google Colab

Use a GPU runtime (Runtime > Change runtime type; an L4 is the intended target). Either open `xoftr/xoftr_pipeline.ipynb` (File > Open notebook > GitHub), or run:

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM
%cd /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM/xoftr
WORKSPACE = "/content/drive/MyDrive/<your-folder>"   # holds HotSightDataset/ and weights_xoftr_640.ckpt
!mkdir -p weights && cp {WORKSPACE}/weights_xoftr_640.ckpt weights/
!python bootstrap.py
```

If the folder already exists, run `!git pull` in it instead of `git clone`. `bootstrap.py` installs the requirements and downloads and converts the MiT-B0 and MiT-B2 weights.

### 4.4 Laptop or workstation

```bash
git clone https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git
cd WILDFIRE-DETECTION-SYSTEM
python -m venv .venv && source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
# PyTorch first. CUDA build for an NVIDIA GPU: pick the command for your driver at https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python xoftr/check_setup.py --workspace workspace      # shows what is ready and how to fix what is not
python -m pytest -q                                    # works from the repository root
```

Put the dataset and checkpoint in the workspace folder, copy the checkpoint into `xoftr/weights/`, then from `xoftr/`: `python bootstrap.py --skip-install`
(downloads the MiT weights) and `python steps/00_make_config.py --workspace ../workspace --quick`. Run the steps with the commands in section 7, without the `!`.

**Smaller GPUs (for example 8 GB laptop GPUs).** These are untested starting points. Use `--batch-size 2` in step 0 (MiT-B2 runs halve it), set
`xoftr_finetune.batch_size` to 2 and `data.num_workers` to 2 (0 on Windows if loading errors appear) in `local_config.json`, and skip MiT-B2 at first
(step 11: `--fusion rgb,cmx_gated --backbones mit_b0`). If memory still runs out, try `--batch-size 1`; smaller training crops (`data.crop_size` 384, `data.stride` 288)
are a last resort and make results not comparable with runs that used 512. Keep the laptop plugged in and time the quick test before the full study.

### 4.5 Working across machines

- **Code** travels through git: edit and test on the laptop, `git push`, then `git pull` in the Colab clone.
- **Data, weights and results** do not go through git. Keep them in the workspace folder (Drive for Desktop shows a Drive folder on the laptop).
- The saved dataset audit stores paths relative to the dataset folder, so it works on any machine with the same dataset.
- Raw XoFTR matches (`match_cache/`) can be copied to another machine's results folder to avoid re-matching. **Do not copy partly trained runs to resume them**: a run folder stores
  the paths of the machine it ran on, so resuming elsewhere stops with a "different configuration" error. Start training fresh on the new machine.
- Use the same settings for a given results folder (section 13).

### 4.6 Verify the setup

`python xoftr/check_setup.py` prints `[ok]`, `[warn]` or `[fail]` per item with a fix line (it installs and downloads nothing). `bootstrap.py` should leave
`weights/mit_b0_imagenet.pth` and `weights/mit_b2_imagenet.pth`. `python -m pytest -q` should report `67 passed` (a test that needs `weights/weights_xoftr_640.ckpt` is skipped without it).

---

## 5. Data

**Dataset:** HotSight, [hotsightdataset/HotSight](https://huggingface.co/datasets/hotsightdataset/HotSight). **It is the only dataset used in this
project**: every model is trained, validated and tested on HotSight's labelled `Data/` folder. No other wildfire dataset (for example FLAME, which an
early design note in `docs/archive/01_pipeline_design.md` mentions) is used, and HotSight's 2,214 pseudo-labelled frames are not used yet. The smoke in the
robustness tests is **synthetic**, generated in code on the HotSight RGB images (section 8.3), not taken from another dataset. These facts come from the
dataset card; the split counts are checked in code.

| Item | Value |
|---|---|
| Content | 951 hand-labelled RGB-thermal frame pairs from two prescribed burns: Canopy (496) and Graminoid (455) |
| Sites | **Canopy**: forest with tree cover, flown at 30–35 m. **Graminoid**: open grassland, flown at 61 m, so fire looks about half as large |
| Clips | frames come in short flight clips (for example Graminoid-06 ... Graminoid-12); one clip, Graminoid-10, holds 36% of the test fire pixels |
| RGB | 2688 x 1512 PNG |
| Thermal | 640 x 360 colourised PNG, upscaled on board from a 160 x 120 sensor, not radiometric |
| Labels | ASCII digits per pixel: 1 Active, 2 Smoldering, 3 Warm, 4 Background, 5 Unknown (Unknown is a scored class) |
| Alignment | hand-fitted IR-to-RGB homography per frame range (`homography.json`) |
| Splits (official CSVs) | graminoid-out 427 / 69 / 455 and canopy-out 406 / 49 / 496 (train / val / test); checked in `xoftr/wildfire/dataset.py:144` |
| Licence | pending according to the dataset card; check before redistributing |

**Split used for every reported result:** the official **graminoid-out** split: train 427 and validation 69 frames, both from Canopy; test 455 frames,
all from Graminoid, never used for training or for any choice. This is a cross-site test: different vegetation, altitude and labelling style.

| Class (label digit) | Meaning |
|---|---|
| Active (1) | open flame; the main target |
| Smoldering (2) | burning without flame |
| Warm (3) | heated ground or recently burnt material |
| Background (4) | unburnt scene |
| Unknown (5) | material that cannot be assessed (for example under dense smoke) |

Labels were drawn on the RGB frames, so thermal is evidence, not ground truth. The thermal camera covers a narrower view than the RGB camera, so part of each RGB
frame has no thermal data. Active covers under 4% of pixels in every split (about 2.7% overall in the audit). Each split holds one **burn site out** as the test set; whole
flight blocks go to validation. Processing is described in sections 8.2-8.3.

---

## 6. Pipeline architecture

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
    S17 --> S18["18_export_results.py"]
    S18 --> OUT[("published_results/, README results table")]
```

| # | Stage | Entry point | Input | Output | Key config |
|---|---|---|---|---|---|
| 0 | settings | `steps/00_make_config.py` | `config.json` | `local_config.json` | `--workspace`, `--quick` |
| 1 | audit | `steps/01_data.py` | dataset folder | saved audit (`manifests/`) | split counts |
| 2 | matching pairs | `steps/02_match_pairs.py` | audit, XoFTR checkpoint | `match_cache/`, `matching_pairs/`, `preprocessed/` | `registration.*` |
| 3 | XoFTR fine-tuning | `steps/03_finetune_xoftr.py` | audit, checkpoint | `xoftr_finetune_<split>/` | `xoftr_finetune.*` |
| 4 | alignment study | `steps/04_registration_study.py` | matches, checkpoints | `registration_summary.csv` | `registration.*` |
| 5-7 | one model | `steps/05_train.py`, `06_evaluate.py`, `07_robustness.py` | aligned inputs | run folder, metrics | `model.*`, `training.*` |
| 10-14 | baseline + ablations | `steps/10_baseline.py` ... `14_ablation_regularization.py` | aligned inputs | run folders, `ablation_state.json` | variants in `study.py` |
| 15-17 | final, robustness, report | `steps/15_final_runs.py`, `16_final_robustness.py`, `17_report.py` | `ablation_state.json` | masks, overlays, tables, `ABLATION_REPORT.md` | `--split` |
| 18 | export | `steps/18_export_results.py` | results folder | `published_results/`, README table | `--dry-run`, `--max-file-mb` |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 7. Running the pipeline

Every stage is a **separate script** in `xoftr/steps/`. Each prints what it is doing, saves its results, writes a progress record to `<results>/progress/`, and can be rerun safely.
Run from `xoftr/`; in Colab prefix commands with `!`. `--split` accepts `graminoid`, `canopy` or `both`. Run `python steps/<script>.py --help` for all options.

### 7.1 Quick test (run this first)

One epoch per model, two models, one alignment variant, graminoid only, results in `results_quicktest/`. It confirms that every stage works on your data and GPU; its scores are meaningless.

```python
!python steps/00_make_config.py --quick --workspace {WORKSPACE}
!python run_all.py --quick
!python status.py
```

`run_all.py` runs steps 1-4 and 10-17 in order and stops at the first failure. It passed if `<workspace>/results_quicktest/ablation_summary.csv` exists and `ablation_errors.csv` does not.

### 7.2 Full study

```python
!python steps/00_make_config.py --workspace {WORKSPACE}        # full settings (40 epochs; XoFTR 8 epochs)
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
!python steps/18_export_results.py                            # values only; fills the README results table
!python status.py
```

Run them **in this order**: steps 17 and 18 come last, and run on an empty results folder they report nothing. The study trains about 20 segmentation models (half on MiT-B2) plus the final runs on both sites; expect many hours
on an L4 (not measured), probably more than one session. To shorten it, narrow step 11 (`--fusion rgb,cmx_gated --backbones mit_b0`).

### 7.3 Step reference

| Step | Script | Purpose | Needs | What to check afterwards |
|---|---|---|---|---|
| 0 | `00_make_config.py` | write the settings file | none | no `[!]` lines |
| 1 | `01_data.py` | audit the dataset (once per dataset; `--force` to redo) | 0 | audit shows 427/69/455 (graminoid) or 406/49/496 (canopy) |
| 2 | `02_match_pairs.py` | XoFTR matching pairs for every image (`--weights finetuned` after step 3) | 1, checkpoint | open a few `matches.jpg` (green: fits the homography, orange: does not) |
| 3 | `03_finetune_xoftr.py` | fine-tune XoFTR on the training split | 1, checkpoint | `history.csv`: `selected=True` marks the kept epoch (epoch 0 = pretrained) |
| 4 | `04_registration_study.py` | compare alignment variants (`--quick`: only the fine-tuned one) | 1 (3) | one row per variant in `registration_summary.csv` |
| 5 | `05_train.py` | train one model, any configuration | 1 | `history.csv` |
| 6 | `06_evaluate.py` | calibrate thresholds, score the test site (`--save-predictions`) | 5 | `metrics.json` |
| 7 | `07_robustness.py` | robustness tests for one model | 5 | `robustness_summary.csv` |
| 10 | `10_baseline.py` | baseline: RGB-only, MiT-B0 | 1 | `ablation_state.json` created |
| 11 | `11_ablation_fusion.py` | ablation A: fusion model x encoder | 10 | winner recorded in `ablation_state.json` |
| 12 | `12_ablation_registration.py` | ablation B: alignment variant (`--quick`) | 11 (3) | same |
| 13 | `13_ablation_preprocessing.py` | ablation C: thermal pre-processing | 12 | same |
| 14 | `14_ablation_regularization.py` | ablation D: regularisation | 13 | same |
| 15 | `15_final_runs.py` | winner and baseline on both sites, masks saved | 10-14 | open some `overlay.jpg` |
| 16 | `16_final_robustness.py` | robustness tests for the final models | 15 | rows for fog, smoke, dark, blur, thermal_off |
| 17 | `17_report.py` | summary tables, `FINAL_RESULTS.md`, `ABLATION_REPORT.md` | any | both reports exist |
| 18 | `18_export_results.py` | export values to `published_results/`, fill the README table | 17 | section 12 |

Common options of steps 10-14: `--split` (the site used to choose settings; **use the same one in steps 10-16**, default graminoid), `--stage train|evaluate|all`
(train and choose winners, or score on the test site later), `--save-predictions` (masks for every variant; large), `--allow-skip` (continue though an earlier step was not run; a step otherwise refuses to run out of order).

### 7.4 One experiment, status and shortcuts

```python
!python steps/05_train.py      --split graminoid --model cmx_gated --backbone mit_b0 --registration provided
!python steps/06_evaluate.py   --split graminoid --model cmx_gated --backbone mit_b0 --registration provided --save-predictions
!python steps/07_robustness.py --split graminoid --model cmx_gated --backbone mit_b0 --registration provided
```

Options: `--model {rgb,thermal,early,cmx,cmx_gated}`, `--backbone {mit_b0,mit_b2}`, `--registration {provided,rgb,xoftr,xoftr_fallback,xoftr_pooled}`,
`--xoftr-weights {pretrained,finetuned}`, `--matching-clahe`, `--thermal-repr {color,gray_clahe}`, `--thermal-dropout P`, `--rgb-corruption P`, `--batch-size N`, `--epochs N`. Use the same
values in steps 5, 6 and 7 for the same model. `python status.py` lists each step's status per split, artifact counts, logged problems, the best validation result so far and the next command;
the full event history is `<results>/progress_log.csv`.

### 7.5 Resuming after a disconnect or reset

Kept on Drive: the dataset, results, progress files, the saved audit, XoFTR matches, checkpoints, fine-tuned XoFTR and the code. Lost: installed packages and the aligned-input cache on the Colab disk.
To resume: mount Drive, `%cd` into `xoftr`, `!git pull`, `!python bootstrap.py`, rerun step 0 **with the same options as before**, then rerun the step that was running. Finished models, matches and steps are skipped; an
interrupted model continues from its last finished epoch (not mid-epoch). The audit is restored automatically; the aligned cache is rebuilt from the saved matches, re-reading images from Drive.

---

## 8. Methodology

### 8.1 Research questions
1. Does adding aligned thermal imagery improve segmentation over RGB-only on a burn site the model has not seen?
2. Which fusion level works best here: input stacking, CMX feature fusion, or gated CMX?
3. Does per-image XoFTR alignment (pretrained, fine-tuned, pooled over a frame range) give better segmentation than the dataset's hand-fitted homography?
4. How do the models degrade under synthetic fog, smoke, darkness, blur, and when the thermal image is unavailable?
5. **(Current focus)** Why is Active-fire recall low on the unseen site, and which changes raise it without losing precision?

### 8.2 Image and tensor sizes

| Stage | Size | Notes |
|---|---|---|
| Source RGB / label masks | 2688 x 1512 | PNG; masks have the same size |
| Source thermal | 640 x 360 | colourised PNG, upscaled on board from 160 x 120, non-radiometric |
| XoFTR input | 640 x 360 per image | grayscale; dimensions rounded down to multiples of 8 |
| XoFTR feature grids | coarse 80 x 45 (1/8), fine 320 x 180 (1/2), fine window 5 x 5 | coarse cross-modal matching, refined to sub-pixel |
| Homography | maps original thermal pixels to original RGB pixels | RANSAC threshold 6 px in original RGB pixels |
| XoFTR fine-tuning | 640 x 360 | thermal randomly perspective-warped, corner jitter up to 8% |
| Working resolution | 1344 x 756 | RGB, label and warped thermal after alignment (scale 0.5) |
| Training crop | 512 x 512 | 4 random crops per image per epoch, half centred on Active/Smoldering pixels |
| Tiled inference | 512 x 512, stride 384 | over the 1344 x 756 image; probabilities averaged where tiles overlap |
| Encoder feature maps (512 crop) | 128, 64, 32, 16 | strides 4, 8, 16, 32 |
| Decoder | fused at 1/4 resolution, upsampled to the input size | |
| Final scoring | 2688 x 1512 | probabilities resized bilinearly to the original grid |

### 8.3 Pre-processing
- **Always:** ImageNet mean/std normalisation; identical flips and crops on RGB, thermal, label and valid mask; strict mask decoding (digits 1-5 only); the recovered thermal frame is used where the dataset provides one (87 frames).
- **Thermal warp:** warped into the RGB frame at working resolution; a **valid mask** marks where warped thermal exists (support eroded by one pixel). Pairs whose RGB-thermal timestamp gap exceeds 0.1 s have thermal switched off.
- **Options compared in the ablation:** `thermal_repr=gray_clahe` (three channels: grayscale, CLAHE-enhanced grayscale, gradient magnitude) and `registration.clahe` (CLAHE on the matching inputs). A grayscale of a colour palette is an image feature, not a temperature.
- **Training augmentation:** random thermal dropout (probability 0.15), random RGB fog/darkness/blur (0.25, severity 0.1-0.5), flips.

### 8.4 XoFTR alignment and fine-tuning
XoFTR is a detector-free, coarse-to-fine transformer matcher for visible-thermal pairs. Matches become a thermal-to-RGB homography fitted with MAGSAC++. A **quality gate** accepts it only with at least 12 matches and 10 inliers,
an inlier ratio of 0.25, coverage of 2% of the image, a median error of at most 6 px and a plausible warp; an alignment **reliability** score accompanies each accepted pair.

| Registration method | Behaviour |
|---|---|
| `provided` | the dataset's homography |
| `rgb` | no thermal |
| `xoftr` | per-image homography; thermal switched off for an image whose fit is rejected |
| `xoftr_fallback` | per-image homography; a rejected fit falls back to the dataset's homography (recorded) |
| `xoftr_pooled` | one homography per dataset frame range, fitted to the matches of all its frames; falls back to the dataset's homography if rejected |

**Fine-tuning** (step 3): HotSight has no depth or camera poses, so ground-truth correspondences come from the dataset's homography combined with a random known perspective warp of the thermal image. The loss follows XoFTR (coarse focal,
fine-window focal, sub-pixel reprojection error). Defaults: AdamW, learning rate 2e-5, 8 epochs, batch 4, backbone frozen for 2 epochs, training split only. The kept checkpoint agrees best with the supplied homography on validation pairs;
epoch 0 is the pretrained model, so the kept checkpoint is never worse than pretrained on that measure. Because those homographies are accurate only to a few pixels (the dataset reports a 2 px median and 15 px worst case), fine-tuning adapts
the matcher to the domain; it cannot exceed the accuracy of its reference.

### 8.5 Models and segmentation techniques
All models use a **MiT (Mix Transformer) encoder** (overlapped patch embedding, spatially-reduced self-attention) and a **SegFormer MLP decoder** (each of four scales projected to 256 channels, upsampled to 1/4 resolution, concatenated, fused, 5-class classifier).

| Model | Structure |
|---|---|
| `rgb` | one encoder on RGB |
| `thermal` | one encoder on the aligned thermal image (masked by validity) |
| `early` | one encoder on RGB, thermal and the valid mask stacked as 7 channels |
| `cmx` | two encoders with CMX rectification (channel and spatial weights exchanged between the streams) and cross-attention fusion at every stage; thermal masked by validity |
| `cmx_gated` | `cmx` with the thermal branch and fused features scaled by valid mask x alignment reliability, so it falls back to RGB where thermal is invalid. An extension, **not a published CMX result** |

| Encoder | Dims | Depths | Parameters (instantiated, with decoder) |
|---|---|---|---|
| MiT-B0 | 32, 64, 160, 256 | 2, 2, 2, 2 | 11,192,013 (`early`: 11,203,021) |
| MiT-B2 | 64, 128, 320, 512 | 3, 4, 6, 3 | 65,511,821 (`early`: 65,533,837) |

Counts were computed by importing the models; every variant except `early` instantiates both branches. CMX fusion attention heads follow the encoder per stage ([1, 2, 5, 8]). ImageNet weights come from `nvidia/mit-b0` and `nvidia/mit-b2`; the fusion modules and decoder are trained from scratch.

### 8.6 Training, inference and detection
- **Loss and optimiser:** class-weighted cross-entropy (weights from 1/sqrt of class frequency, clipped to 0.2-5) + 0.5 x Dice; AdamW (learning rate 6e-5, weight decay 0.01), cosine schedule, mixed precision, gradient clip 1.0, early stopping after 8 epochs without validation gain, seed 42.
- **Crops:** half of the training crops are centred on a fire pixel, to counter the class imbalance. Full training state (model, optimiser, scheduler, scaler, random generators) is saved every epoch.
- **Inference:** sliding 512 x 512 tiles, stride 384, averaged softmax, resized to the original grid, argmax.
- **Detection** is derived from the masks: connected components (8-connectivity) of Active/Smoldering of at least 16 pixels give boxes, centroids and mean probabilities (`regions.json`); probability thresholds are chosen on validation (maximum pixel F1). There is no separate detector network.

### 8.7 Synthetic smoke (training and test)

HotSight has few frames with heavy smoke, so smoke is **added in code** to the RGB image. Each pixel is blended toward a smoke colour with an
opacity `o` between 0 (clear) and 1 (fully hidden): `rgb' = (1 - o) * rgb + o * smoke_colour`. The thermal image is left unchanged, because
long-wave infrared passes through smoke far better than visible light.

| Use | Generator | Opacity |
|---|---|---|
| **Test only** (never in training) | fractal-noise plume | `o = min(1.6 x level x noise, 0.97)` for level 0.4, 0.6, 0.8, 1.0 |
| Training (A2, A3, A4) | three different generators: soft plumes, a near-uniform veil, a broad drifting cloud ("billow"); 70% of crops | severity drawn from 0.2–0.9; the exact opacity map is kept as the target of the visibility head |

Measured on the test images:

| Test smoke level | Mean opacity | Pixels with o > 0.3 | Pixels with o > 0.6 (dense) |
|---|---|---|---|
| 0.4 | 0.32 | 54% | 1% |
| 0.6 | 0.47 | 80% | 27% |
| 0.8 | 0.62 | 90% | 54% |
| 1.0 | 0.73 | 94% | 70% |

"Dusk" adds 50% darkness on top of smoke 0.8. Under the training `footprint` label rule, pixels hidden by dense smoke (o > 0.6) and outside the thermal
view get no loss, since nothing can see the material there.

### 8.8 Study settings and parameters (`xoftr/ablations/`)

Shared by every study below: MiT-B0 encoder (ImageNet weights), SegFormer decoder (256 channels), AdamW, learning rate 6e-5, weight decay 0.01,
cosine schedule, mixed precision, gradient clip 1.0, batch 4, 512 x 512 crops (4 per image per epoch) at the 1344 x 756 working resolution, flips,
seed 42. The checkpoint is the epoch with the best **validation Active recall** whose Active precision is at least 0.3. Early stopping
after 8 epochs without a gain. Hardware: one laptop RTX 4060 (8 GB).

| Setting | A1 vanilla | A2 RGB reference | A2 proposed | A3 recall recipe | A4 Phase 2 fusion |
|---|---|---|---|---|---|
| Model | `rgb`, `early` | `rgb` | `cmx_vis` (visibility-gated CMX) | `rgb` | `cmx_vis` |
| Alignment | manual homography | XoFTR pooled, manual fallback | XoFTR pooled, manual fallback | XoFTR pooled, manual fallback | XoFTR pooled, manual fallback |
| RGB input | as recorded | CLAHE | CLAHE | CLAHE | CLAHE |
| Thermal input | colour palette | (not used) | colour palette | (not used) | relative-heat channel + random gain/offset |
| Loss | cross-entropy | cross-entropy | cross-entropy + smoke-opacity loss (BCE + Dice) | class-weighted CE + focal-Tversky on Active (α 0.7, β 0.3) | A3 loss + opacity loss + thermal auxiliary loss (0.3) |
| Augmentation | flips | smoke 70%, dark 20%, scale 0.6–1.4 | same | smoke, dark, scale **0.4–1.4** | A3 + thermal dropout 50%, RGB dropout 10% |
| Epochs | 15 | 15 | 15 | 30, weight EMA 0.999 | 30, weight EMA 0.999 |
| Fusion details | stacked input | — | gate = alignment trust x σ(net(features, opacity)) | — | no thermal leak outside view; gate + κ·(opacity − 0.5), κ learned at 20x lr |
| Decision rule | — | reference | val smoke-0.8 recall > reference | val clean and smoke-0.8 recall both +0.03 | val smoke-0.8 recall +0.03, clean −0.03 at most |

**Detection operating point.** Besides the plain argmax, each run picks an Active **alarm threshold** on validation: the threshold with the highest recall
whose precision is still at least 0.3. Test recall is reported at both.

All hyperparameters with their source lines: **[docs/HYPERPARAMETERS.md](docs/HYPERPARAMETERS.md)**.

---

## 9. Experiments: the baseline and the ablation study

### 9.1 The baseline
**Baseline = RGB-only, MiT-B0 encoder, SegFormer decoder** (`model = rgb`, `backbone = mit_b0`; run folder `<split>_rgb_provided_b0_color`).
- It sees **only the RGB image**; thermal, its alignment and thermal pre-processing have no effect on it (`provided` in its name is just the default alignment setting and is ignored).
- It is trained **exactly like every other variant** (same loss, optimiser, schedule, crops, augmentation, early stopping, splits and evaluation). Only the factor named in an ablation step changes.
- **Why this baseline:** it answers "what does RGB alone achieve on an unseen burn site?". Every claimed benefit of thermal, fusion or better alignment is measured as a difference (**delta**) from this run, on the same site, with the same metric.

### 9.2 How the ablation works
An **ablation study** compares variants that differ in one factor. Each step varies one factor around the best setting found so far; the variant with the best **validation mIoU** is carried forward (stored in `ablation_state.json`). **Test scores are reported but never used to choose.**
Every run is compared with the baseline through `delta_*_vs_baseline` columns in `ablation_summary.csv`; step 17 also writes `ABLATION_REPORT.md`, which explains the baseline, what each step changes, how each variant differs from the setting it was varied around and from the baseline, and the measured numbers.

| Step | Factor varied | Variants | How they differ |
|---|---|---|---|
| 10 | baseline | RGB-only, MiT-B0 | the reference |
| 11 (A) | fusion x encoder | rgb, thermal, early, cmx, cmx_gated, each with MiT-B0 and MiT-B2 | how thermal enters the network, and encoder size; alignment fixed to the dataset homography |
| 12 (B) | alignment | xoftr, xoftr_fallback, xoftr_pooled (pretrained); xoftr_fallback, xoftr_pooled (fine-tuned); xoftr_fallback + CLAHE before matching | how the thermal-to-RGB homography is obtained, using the best thermal model from A |
| 13 (C) | thermal pre-processing | colour as given vs [grayscale, CLAHE, gradient] | the thermal representation fed to the network |
| 14 (D) | regularisation | thermal dropout off; RGB corruption off | two augmentations |

Steps 12 and 13 vary the best model that uses thermal (an RGB-only winner has nothing to align or pre-process). The sequence is not a full grid, and an identical variant (for example `rgb` + MiT-B0 equals the baseline) is listed once.
Run folders are named `<split>_<model>_<registration>_<b0|b2>_<thermal_repr>` plus extra settings, e.g. `graminoid_cmx_gated_xoftr_fallback_b0_color_weightsfinetuned`.

### 9.3 Step-by-step ablation studies (`xoftr/ablations/`)
The newer, step-by-step route runs **one study at a time**. It starts from a vanilla baseline with no special techniques. Each study starts from the setting the previous one carried forward and adds one kind of change. The main metric is **Active-fire recall**, always shown next to Active precision, mIoU and Dice. Each study has its own folder, script, README and results.

| Study | What it tests | Status |
|---|---|---|
| [A1](xoftr/ablations/A1_baseline/README.md) | Vanilla RGB-only baseline, vanilla RGB + thermal, XoFTR matching pairs | done ([results](#111-baseline-results-study-a1-full-run)); re-analysed under the scoring rules below from the same data (`ablations/A1_baseline/reanalyse.py`, no retraining) |
| [A2](xoftr/ablations/A2_smoke_aware_fusion/README.md) | Robust detection under smoke and low visibility: RGB-only CLAHE, XoFTR alignment (pooled per frame range, checked at hand-clicked landmarks), smoke/darkness/scale training, and CMX fusion whose gate uses a visibility head supervised with the exact smoke opacity. Chosen by validation Active recall under smoke | done; claim **not met** ([results](#113-study-a2-smoke-aware-fusion)) |
| Phase 0 (`phase0_measure.py`) | No training: decoding rules (argmax, alarm threshold, logit adjustment), test-time scale, per-clip recall, where missed fire goes | done ([results](#114-phase-0-why-recall-is-low)) |
| [A3](xoftr/ablations/A3_recall_recipe/) | Stronger RGB recipe for recall: class-weighted CE + focal-Tversky on Active, scale 0.4–1.4, 30 epochs, weight EMA | done; **helps** ([results](#115-study-a3-recall-recipe)) |
| Thermal check (`phase2_thermal_check.py`) | Thermal-only model, 4 epochs, relative-heat thermal: does thermal alone carry fire evidence? | done; passes the stop rule ([results](#116-phase-2-thermal-only-check)) |
| [A4](xoftr/ablations/A4_phase2_fusion/) | Phase 2 fusion on the A3 recipe: heat thermal, modality dropout, thermal auxiliary loss, no thermal leak, smoke-aware gate | implemented and tested, **not trained yet** |

The plan behind A3 and A4 (causes of low recall, the literature it draws on, stop rules) is in [`xoftr/ablations/RECALL_PLAN.md`](xoftr/ablations/RECALL_PLAN.md).

Scoring rules for every study:
- **Checkpoint:** the run keeps the checkpoint with the best validation **Active recall**, as long as Active precision is at least 0.3.
- **Recall:** both **pixel recall** (how much of the fire is outlined) and **frame recall** (was the fire noticed) are reported.
- **Seeds:** each setting can run with several **seeds**, and tables show the mean ± spread.
- **Directions:** studies can run in **both directions**: held out Graminoid, and held out Canopy.

Run A1 from `xoftr/` after steps 0 and 1:
```bash
python steps/00_make_config.py --study-seeds 42 43 44              # once: 3 seeds per study setting
python steps/01_data.py --split both                                # once: dataset audit for both directions
python ablations/A1_baseline/run.py --split both --seeds 42 43 44  # writes <results>/studies/<split>/A1_baseline/
python ablations/A1_baseline/export_results.py --split both        # values into ablations/A1_baseline/results/<split>/
```

---

## 10. Validation, testing and evaluation

### 10.1 Validation (checks that keep the experiments trustworthy; none touches test labels)
- **Data (step 1):** official split counts; mask length and digits 1-5 only; every frame's homography range exists; image sizes; recovered thermal frames; no burn site in both train and test. The audit is saved and reused.
- **Alignment (steps 2-4):** every fit passes the quality gate or is rejected/fallen back and recorded; `matches.jpg` and `registration.json` allow visual inspection; `registration_summary.csv` counts accepted, fallback and rejected frames. XoFTR fine-tuning is validated each epoch on validation pairs, with epoch 0 (pretrained) as reference.
- **Training:** after every epoch the whole validation split is predicted with tiled inference and its mIoU computed; the best epoch is kept; training stops early without improvement. Validation uses whole flight blocks, so neighbouring frames never straddle train and validation.
- **Selection and calibration:** ablation winners and the Active/Smoldering probability thresholds are chosen on the validation split only.

### 10.2 Testing (automated)
```bash
python -m pytest -q          # from the repository root or xoftr/; 67 tests (test_pipeline.py, test_studies.py)
```
Tests use small synthetic data and need no dataset, GPU or downloads. They cover: mask decoding and Unknown scoring, homography direction, tiling edges, model forward passes, no thermal leakage when invalid, one-epoch training/resume/evaluation,
XoFTR fine-tuning ground truth and loop, matching-pair export, the portable audit, step 0, the setup checker, the notebook cells, and all step scripts run in order (including refusing to run out of order, separate train and evaluate stages, skipping finished work, values-only export and the README table update). `test_studies.py` covers the study rules (checkpoint by Active recall, seeds, run names that never change for finished runs), the smoke generators and their exact opacity, the label rules under smoke, the visibility head and gate, focal-Tversky, EMA resume, the heat thermal representation, and the Phase 2 changes (no thermal leak outside the view, the fusion model equal to the RGB model when every gate is closed, the smoke term of the gate, the thermal auxiliary head, labels under RGB/thermal dropout).
CI (`.github/workflows/tests.yml`) runs the suite on CPU on every push and pull request (passing on GitHub). No linter or formatter is configured. A real-data integration test is the quick test ([7.1](#71-quick-test-run-this-first)).

### 10.3 Evaluation
**Protocol.** Train on the training split, select on validation, score once on the held-out burn site, at the original 2688 x 1512 resolution. The ablation uses graminoid-out; the final runs use both official splits.

| Metric | Definition |
|---|---|
| IoU (per class), mIoU | TP / (TP + FP + FN); mIoU averages over classes present in truth or prediction |
| F1 / Dice | 2TP / (2TP + FP + FN); reported as macro-F1 |
| Pixel accuracy, precision, recall | per class in `metrics.json`; confusion matrix rows are true classes |
| Footprint scores | the same metrics restricted to the region the thermal camera sees, so alignment methods compare on identical pixels |
| Frame detection F1 | a frame is positive for Active (or Smoldering) if it contains a component of at least 16 pixels; frame-level, **not** object-detection AP |
| PR curves | 1000-bin pixel approximation for Active and Smoldering |
| Time and memory | segmentation seconds per frame and peak GPU memory (registration excluded) |

Active and Smoldering IoU are the key columns (Active is under 4% of pixels, so mIoU alone can hide failures on fire). **Robustness** (steps 7 and 16): the test site is re-scored with synthetic fog (3 levels), smoke (3), darkness (2), blur (2) on the RGB image and with thermal off,
holding alignment fixed; these are stress tests, not evidence about real smoke.
**Reading the tables:** `registration_summary.csv` reports `accepted`, `fallback_to_supplied` and disagreement with the dataset's homography (**not** ground-truth error, since those homographies are themselves approximate; a segmentation gain is stronger evidence);
`ablation_summary.csv` has one row per evaluated run with `delta_*_vs_baseline`; `robustness_summary.csv` one row per run, corruption and level.

---

## 11. Results

### 11.1 Baseline results (study A1, full run)

The vanilla baseline from [study A1](xoftr/ablations/A1_baseline/README.md). Training and validation use the Canopy site; test uses the held-out Graminoid site (`graminoid` split file). 15 epochs per model, batch size 4, on an RTX 4060. Vanilla means MiT-B0, unweighted cross-entropy, random crops and flips only, no thermal dropout or RGB corruption, colour thermal, and the dataset's homography. Single runs, one seed.

| Model | Val Active recall | Val Active precision | Val Active F1/Dice | Val mIoU | Val missed fire frames | Test Active recall | Test Active precision | Test Active F1/Dice | Test mIoU | Test missed fire frames |
|---|---|---|---|---|---|---|---|---|---|---|
| **Baseline: RGB only** | 0.7835 | 0.5940 | 0.6757 | 0.3872 | 17.9% | **0.3840** | 0.6541 | 0.4839 | 0.2508 | 5.0% |
| Vanilla RGB + thermal (stacked) | 0.7439 | 0.5840 | 0.6543 | 0.3864 | 7.5% | **0.4020** | 0.6295 | 0.4906 | 0.2804 | 6.6% |

- **Main finding:** Active-fire recall falls from about 0.75–0.78 on validation to about 0.38–0.40 on the unseen test site, so most Active-fire pixels on the new site are missed. The next studies target this gap.
- **Thermal with no tricks:** on test, it adds +0.018 Active recall and +0.030 mIoU. On validation it misses fire in far fewer images (7.5% vs 17.9%), though its pixel recall is slightly lower.
- **XoFTR matching (pretrained):** accepted 51 of 951 pairs. On those it agrees with the dataset's homography within 1.7 px. The 913 px figure in the export is the median over rejected fits too, so it's misleading.
- **Full numbers:** [`xoftr/ablations/A1_baseline/results/RESULTS.md`](xoftr/ablations/A1_baseline/results/RESULTS.md) has per-class scores, frame-level detection, training curves, the data split and the exact settings.

### 11.2 A1 re-analysis and synthetic-smoke test (no retraining)

From the exported A1 values ([`REANALYSIS.md`](xoftr/ablations/A1_baseline/results/REANALYSIS.md)) and the A1 checkpoints scored with synthetic smoke on the RGB image ([`SMOKE.md`](xoftr/ablations/A1_baseline/results/smoke/SMOKE.md)):

| Finding | Evidence |
|---|---|
| Fires are noticed but drawn too small | Test frame recall about 95%, pixel recall about 40% |
| A recall-oriented alarm threshold is the cheapest gain | Chosen on validation, it raises test pixel recall from about 0.36 to 0.54–0.59 (precision about 0.4) |
| Validation is noisy | Validation recall varies ±0.012–0.017 between late epochs; gaps under about 0.03 are noise |
| **Naive fusion is not smoke-robust** | Test Active recall, clean → smoke 0.8: RGB 0.38 → 0.27, **RGB + thermal 0.40 → 0.23**. Frame recall: RGB 0.95 → 0.87, RGB + thermal 0.93 → 0.79 |

Stacking thermal onto RGB doesn't make the model robust to smoke. It has to learn when to trust thermal, which is what A2 tests.

### 11.3 Study A2: smoke-aware fusion

**Pipeline** ([README](xoftr/ablations/A2_smoke_aware_fusion/README.md)): RGB-only CLAHE; pooled XoFTR alignment with a verified fallback to the
manual homography; training with synthetic smoke (exact opacity maps), low light and random scale; CMX fusion with a per-pixel gate driven by a
smoke-opacity (visibility) head; an alarm threshold chosen for recall. 15 epochs, seed 42.

**Alignment check (no labels, all 951 frames):**

| Alignment | Frames aligned by XoFTR itself | Fallback to manual | Median disagreement with manual (own frames) |
|---|---|---|---|
| XoFTR per frame | 51 (5%) | 0 (thermal off when rejected) | 1.72 px |
| **XoFTR pooled per frame range (used)** | 147 (15%) | 802 | 1.37 px |
| XoFTR pooled, RGB-CLAHE before matching | 147 (15%) | 802 | 1.54 px (no gain, so no CLAHE) |

Under test smoke on the RGB image, XoFTR still aligns 43–44 of the 51 frames it aligns when clear (84–86%). On the test set XoFTR's own alignment is used
on only 15 of 455 frames; the rest use the manual homography. The pipeline is best described as "XoFTR with manual-homography fallback".

**Claim check (validation decides, test is reported):**

| Model | Val clean Active recall | Val smoke 0.8 recall | Val smoke 0.8 precision | Test clean recall | Test clean recall at alarm threshold | Test smoke 0.8 recall | Test thermal missing recall | Smoke-map IoU |
|---|---|---|---|---|---|---|---|---|
| RGB reference (CLAHE + smoke training) | **0.732** | **0.623** | 0.566 | 0.336 | 0.521 | **0.266** | 0.336 | — |
| Proposed: visibility-gated CMX | 0.677 | 0.498 | 0.607 | **0.353** | **0.563** | 0.211 | 0.374 | 0.597 |

The proposed model is **0.125 below** the RGB reference on validation smoke 0.8, so the claim is not met. The gate test (`gate_test.py`) explains why:
- **The gate ignores the smoke map:** forcing the predicted opacity to 0 or 1 moves the gate by at most 0.004 and changes no metric.
- **The visibility head is mostly its fixed dark-channel prior** (its learned correction is close to 0).
- **Thermal alone adds almost nothing through this model:** with RGB replaced by grey, test AP is 0.039 against a chance level of 0.040.
- **Thermal leaks outside its view:** rectified features flow into the next encoder stage, and outside the thermal view this lowers recall (−0.058 on validation).
- **The RGB stream co-adapts:** it is less smoke-robust than the reference's.

These findings drive Phase 2 (A4). Details: [`PLAN_V3.md`](xoftr/ablations/A2_smoke_aware_fusion/PLAN_V3.md).

### 11.4 Phase 0: why recall is low

`ablations/phase0_measure.py` re-scores the A2 runs with no training (thresholds and logit adjustment chosen on validation):

| Finding (RGB reference, test) | Number |
|---|---|
| Argmax recall vs recall at the validation-chosen alarm threshold | 0.336 → **0.521** (precision 0.73 → 0.45) |
| Logit adjustment τ = 1.0 (bias toward Active) | recall 0.516, precision 0.41 |
| Fire is noticed in almost every frame | frame recall 0.998; 85% of fire regions are touched |
| Where missed Active pixels go | 22% predicted Warm, 40% Background (site and label shift) |
| One clip dominates the misses | Graminoid-10 holds 36% of test fire pixels at recall 0.12 (0.25 at threshold) |
| Without Graminoid-10 | recall 0.46 (argmax), 0.67 (threshold) |
| Test-time downscaling for the higher flight altitude | no reliable gain (0.516–0.536 at threshold) |

So there is no code bug. Low pixel recall comes from the site change (forest → grassland, 30 m → 61 m), from Graminoid's wider hand-drawn
fire polygons, and from argmax decoding. The cheapest fix is the alarm threshold.

### 11.5 Study A3: recall recipe

Class-weighted cross-entropy plus a focal-Tversky term on Active (α 0.7 for missed fire, β 0.3 for false alarms), scale augmentation 0.4–1.4 for the
altitude change, and 30 epochs with a weight moving average (EMA 0.999). Same RGB model as the A2 reference.

| Metric | A2 RGB reference | A3 recipe | Change |
|---|---|---|---|
| Val clean Active recall (precision) | 0.732 (0.602) | **0.778** (0.560) | +0.046 |
| Val smoke 0.8 Active recall (precision) | 0.623 (0.566) | **0.663** (0.565) | +0.040 |
| Test clean recall (precision) | 0.336 (0.729) | **0.401** (0.699) | +0.065 |
| Test clean recall at alarm threshold (precision) | 0.521 (0.451) | **0.542** (0.467) | +0.021 |
| Test clean frame recall | 0.998 | 1.000 | |
| Test mIoU | 0.191 | 0.229 | +0.038 |
| Test smoke 0.6 / 0.8 recall | 0.328 / 0.266 | 0.366 / 0.282 | +0.038 / +0.016 |
| Test smoke 0.8 at dusk recall | 0.222 | 0.248 | +0.026 |

Verdict (validation only): **HELPS**, since both validation recalls rose by more than 0.03 with precision above 0.3. It is a single seed, so differences
below about 0.04 may be noise. Run: `S_graminoid_rgb_xoftr_pooled_b0_color_e30_s42_158f3eee`.

### 11.6 Phase 2: thermal-only check

Before more fusion work: does thermal **alone** carry Active-fire evidence? A thermal-only MiT-B0 was trained for 4 epochs on the aligned thermal, converted
from the colour palette to one **relative-heat** channel (`palette_to_heat`: blue → red → white mapped to 0.25 → 0.9 → 1.0), with random gain/offset.

| Split | Active AP | Recall at precision ≥ 0.3 | Recall (argmax) | Precision |
|---|---|---|---|---|
| Validation | 0.198 | 0.122 | 0.053 | 0.428 |
| Test | 0.121 | 0.003 | 0.002 | 0.404 |

The stop rule was: stop if validation AP < 0.12 **and** recall at P ≥ 0.3 < 0.15. Validation AP is 0.198, so the result is **continue**. The heat input is far
better than the colour palette: test AP 0.121 against chance level 0.04, where the palette gave 0.039. But thermal alone almost never makes a confident
fire call, so it can only help RGB, not replace it.

### 11.7 Next: A4 Phase 2 fusion (implemented, not trained)

From `xoftr/`:
```bash
python ablations/A4_phase2_fusion/run.py --quick     # 1 epoch, checks it trains
python ablations/A4_phase2_fusion/run.py --screen    # 4 epochs: validation recall and the gate's smoke weight per stage
python ablations/A4_phase2_fusion/run.py             # 30 epochs, compared with the A3 recipe (reused), writes VERDICT.md
```

### 11.8 Earlier quick test (one-shot pipeline, 1 epoch)

The table below comes from the older one-shot pipeline (`steps/10`–`17`), exported by `steps/18_export_results.py`, which replaces it on each run. **If the Source line names `results_quicktest`, these are 1-epoch quick-test numbers, not meaningful scores.**

<!-- RESULTS:START -->
| Run | Split | Role | Model | Encoder | Alignment | Val mIoU | Test mIoU | Test macro-F1 | Active IoU | Smoldering IoU | Δ test mIoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `graminoid_rgb_provided_b0_color` | graminoid | baseline | rgb | MiT-B0 | none (RGB-only) | 0.2984 | 0.2704 | 0.4145 | 0.3115 | 0.1080 | +0.0000 |
| `graminoid_cmx_gated_provided_b0_gray_clahe` | graminoid | final | cmx_gated | MiT-B0 | provided | 0.3496 | 0.2930 | 0.4434 | 0.3137 | 0.2530 | +0.0226 |

Source: `published_results/results_quicktest/ablation_summary.csv` (full numbers) and `published_results/results_quicktest/ABLATION_REPORT.md` (the baseline and every ablation explained). Exported 2026-11-16 21:47:34 from commit `f731945`; single runs (one seed each), differences may be noise.
<!-- RESULTS:END -->

Only numbers are published (no segmentation masks or images). Where they live: [section 12](#12-publishing-results-to-github).

---

## 12. Publishing results to GitHub

**Do not commit the whole results folder**: checkpoints can exceed GitHub's 100 MB per-file limit and thousands of images bloat the repo. Step 18 copies **only values** (CSV, JSON, Markdown, text) into `published_results/<results folder>/`:
the summary tables, metrics, training histories, progress, and `ABLATION_REPORT.md`. It writes the single results table of [section 11](#11-results) into this README. It never copies segmentation masks, overlays or other images, checkpoints, matches or matching pairs.
Options: `--dry-run` (list only), `--max-file-mb` (skip big files, default 5), `--out`, `--readme PATH`, `--no-readme`, `--examples N` (optionally N example overlays per run; default 0).

**1. Export** (from `xoftr/`, after step 17):

```python
!python steps/18_export_results.py
```

**2. Commit and push** from the repository folder (Colab shown; replace the three values in quotes, not angle-bracket placeholders):

```python
%cd /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM
import subprocess
from getpass import getpass
NAME, EMAIL, BRANCH = "Your Name", "you@example.com", "results/full-study"

def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True); print((r.stdout + r.stderr).strip())

git("config", "user.name", NAME); git("config", "user.email", EMAIL)
git("switch", "-c", BRANCH)
git("add", "-f", "published_results", "README.md")     # -f only if your checkout predates the .gitignore fix (git pull removes the need)
git("commit", "-m", "Add results")
token = getpass("GitHub token (not stored)")
url = f"https://x-access-token:{token}@github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git"
r = subprocess.run(["git", "push", url, BRANCH], capture_output=True, text=True)
print((r.stdout + r.stderr).replace(token, "***"))     # keeps the token out of the output
```

**The token.** GitHub > Settings > Developer settings > Personal access tokens. Fine-grained: Repository access "Only select repositories" with this repository, and **Contents: Read and write**; or a classic token with the `repo` scope. Never paste a token into a notebook cell's text, a file or a chat, and delete or expire it afterwards.
A 403 "permission denied" while your account owns the repository means the token is read-only or lacks this repository. Without a token, use an SSH deploy key with write access, or copy `published_results/` to a laptop and push there (Git signs you in through the browser).
Then open a pull request from the `results/...` branch to merge the results and the filled README table into the code branch.

---

## 13. Outputs and configuration

### 13.1 Results folder
Under the results folder (`<workspace>/results/`, or `results_quicktest/`):

```text
progress/<step>__<split>.json     status, timing, per-item results and the code version (git commit) of every step
progress_log.csv                  one line per event, all steps
ablation_state.json               candidates, winners and carry-forward bookkeeping
manifests/                        saved dataset audit (relative paths; reused on any machine)
registration_summary.csv          alignment quality per variant (step 4)
ablation_summary.csv              every evaluated run with delta_*_vs_baseline columns
robustness_summary.csv            scores under each corruption (steps 7, 16)
ablation_errors.csv               failed or skipped experiments (exists only if there were problems)
FINAL_RESULTS.md, ABLATION_REPORT.md   short summary; the explained baseline and ablation report
match_cache/<id>/<image>.npz      raw XoFTR matches (reused after resets)
matching_pairs/<signature>/<image>/   matches.npz, matches.csv, matches.jpg, registration.json
preprocessed/<signature>/<image>/     rgb.jpg, thermal_aligned.jpg, thermal_gray_clahe_gradient.jpg, thermal_valid_mask.png, alignment_overlay.jpg, info.json
xoftr_finetune_<split>/           best.ckpt, last.ckpt, history.csv, done.json
<run_name>/                       config.json, history.csv/.json, best.pt, last.pt, train_done.json, alarm_thresholds.json,
                                  evaluation/test/ metrics.json, per_image.csv, confusion_matrix.csv/.png, active_pr.json, smoldering_pr.json,
                                    predictions/<image>/ labels.png, colour.png, overlay.jpg, uncertainty.png, regions.json
                                  evaluation/test_<corruption>_<level>_fixed_alignment/   robustness runs
```

`<signature>` is a hash of the registration settings, so each alignment variant has its own folder. `labels.png` holds class IDs 1-5, `colour.png` the colour mask, `overlay.jpg` a blend with the RGB image, `uncertainty.png` the normalised prediction entropy.
Masks and overlays are saved for the final and baseline runs; add `--save-predictions` to save them for every variant.

### 13.2 Configuration
`xoftr/config.json` holds defaults (groups `registration`, `data`, `model`, `training`, `evaluation`, `exports`, `xoftr_finetune`, `anomaly`); step 0 writes your copy, `local_config.json` (git-ignored). Override through step 0 (`--workspace`, `--epochs`, `--xoftr-epochs`, `--batch-size`,
`--device`, `--data-mode drive|local`, `--cache-on-drive`, `--cache-dir`, `--results-name`) or per experiment through the step arguments. `--data-mode drive` (default) reads HotSight in place; `local` copies it to local disk first (faster reads, repeated after each Colab reset).
`config.json` contains Colab-style absolute defaults that step 0 replaces. The code reads **no environment variables**. **Keep the same settings for a results folder**: resuming with a changed configuration stops with an error; use a new `--results-name` for a different setup.
Full key reference: [docs/HYPERPARAMETERS.md](docs/HYPERPARAMETERS.md).

---

## 14. Reproducibility

- **Seed:** 42 (`config.json`); each run folder stores its `config.json`. One seed per experiment; GPU kernels and mixed precision are not bit-exact.
- **Versions:** `timm==1.0.15` pinned; other packages have ranges (`xoftr/requirements.txt`). `bootstrap.py` writes `environment.json`.
- **Code and data version:** every `progress/*.json` records the short git commit; the audit stores a content hash of every dataset file. Tag a commit (`git tag study-v1`) when you report results.
- **Hardware:** every reported study ran on one laptop RTX 4060 (8 GB), batch 4, `num_workers` 2. Colab L4 also works.
- **Run names:** a study run is named by a digest of its settings (for example `S_graminoid_rgb_xoftr_pooled_b0_color_e30_s42_158f3eee`), so rerunning a command with unchanged settings reuses finished work, and a changed setting always starts a new run.
- **Reproducing a result:** run the study command (sections 9.3 and 11) with the same settings and seed; each run folder stores `config.json`, `history.json` and per-condition `metrics.json`. Every number in the report is read from these files through `deliverables/report/make_figures.py` (→ `deliverables/report/numbers.json`).

---

## 15. Troubleshooting and FAQ

| Symptom | Cause and fix |
|---|---|
| `No such file ... steps/00_make_config.py` | old clone: `git pull` |
| `weights_xoftr_640.ckpt is missing` | copy it to `xoftr/weights/`; XoFTR steps are skipped and logged otherwise |
| `[missing] ... manifest ...` | run `steps/01_data.py` for that split (no saved audit, or the dataset moved) |
| `Earlier step(s) not finished` | run ablation steps in order, or `--allow-skip` |
| status shows steps 01-16 "not run" but 17 "done" | steps 17/18 ran before the study; run steps 1-16 first (7.2) |
| `Run directory has a different configuration` | settings changed mid-study: restore them or use a new `--results-name` |
| `Official split counts changed` | the dataset differs from what the code expects |
| `Checkpoint model or held-out split differs` / `Alarm thresholds belong to a different checkpoint` | evaluate with the same options used for training |
| `Non-finite loss` | `FloatingPointError`; inspect inputs, lower the learning rate |
| `CUDA is unavailable` | select a GPU runtime or use `--device cpu` for tiny checks |
| CUDA out of memory | smaller `--batch-size` in step 0; skip MiT-B2 first (4.4) |
| an experiment failed | see `<results>/ablation_errors.csv`; the study continues past failed experiments |
| `git add published_results` adds nothing | an old `.gitignore` hid the folder: `git pull`, or `git add -f published_results` |
| `<` / `>` syntax errors in the push cell | placeholders in angle brackets must be replaced, not typed |
| push gives 403 | token is read-only or lacks this repository ([section 12](#12-publishing-results-to-github)) |
| data-loader errors on Windows | set `num_workers` to 0 in `local_config.json` |

**Should the data audit run for every run?** No. It fingerprints every dataset file, so run it once per dataset; the saved audit (relative paths) is reused automatically, after a Colab reset and on another machine with the same dataset. Use `--force` only if the dataset changes.
**Repeat matching for every run?** No; raw matches are saved and the aligned cache is rebuilt from them. **Read data from Drive or copy locally?** Drive (default) needs no copy but reads are slower; `--data-mode local` copies once per session.
**Can I run on a laptop without a GPU?** Only tests and tiny checks. **Why validation, not test, for choices?** Choosing on test scores would leak the held-out site into model selection and overstate generalisation.

---

## 16. Limitations and roadmap

- **Limitations:** HotSight thermal is colourised and non-radiometric (grayscale is not temperature); labels were drawn on RGB; the dataset's homographies are approximate, so XoFTR "disagreement" with them is not ground-truth error and fine-tuning adapts the matcher rather than proving better alignment;
  smoke removes RGB texture where fire is, so matching can fail on the hardest frames (the fallback variants exist for that); one seed per experiment; detection is derived from masks and frame-level F1 is not detection AP; `cmx_gated` is an extension, not a published result; MiT-B0/B2 with a SegFormer decoder is a baseline, not a claimed state of the art;
  the full one-shot study (steps 10-17) has not been run on a GPU; the HotSight licence was pending.
- **Results are preliminary:** one seed per run (differences below about 0.04 may be noise); one held-out direction (Graminoid) reported; smoke is synthetic; XoFTR's own alignment is used on only 15 of 455 test frames; test Active recall at argmax is still 0.34-0.40 (0.52-0.56 at the alarm threshold).
- **Next (Phase 2, then planned):** train A4; then more and better data (Canopy pseudo-labelled HotSight frames, fire copy-paste), component-level recall, and a smoke check on real smoky frames ([RECALL_PLAN.md](xoftr/ablations/RECALL_PLAN.md)).
- **Not implemented** (planned only in [docs/archive/02_hotsight_pipeline.md](docs/archive/02_hotsight_pipeline.md)): GAN-based pre-processing, HotSight pseudo-label training, Sigma / Mask2Former / DINOv2 variants, real-time or video operation.
- **Housekeeping:** no `LICENSE` file; no linter or formatter; `docs/archive/01_pipeline_design.md` describes an earlier FLAME-based plan that was not used (only HotSight is used).

---

## 17. References

**Dataset (the only one used).**
- HotSight: paired drone RGB-thermal imagery with pixel-level combustion-state labels. Hugging Face,
  [hotsightdataset/HotSight](https://huggingface.co/datasets/hotsightdataset/HotSight).

**Methods used in the code.**

| # | Reference | Used for |
|---|---|---|
| 1 | Ö. Tuzcuoğlu et al., "XoFTR: Cross-modal feature matching transformer," CVPR Workshops 2024. [arXiv 2404.09692](https://arxiv.org/abs/2404.09692) | RGB-thermal matching and alignment (`wildfire/registration.py`, `vendor/xoftr`) |
| 2 | J. Sun et al., "LoFTR: Detector-free local feature matching with transformers," CVPR 2021. [arXiv 2104.00680](https://arxiv.org/abs/2104.00680) | the matcher design XoFTR builds on |
| 3 | D. Barath et al., "MAGSAC++, a fast, reliable and accurate robust estimator," CVPR 2020. [arXiv 1912.05909](https://arxiv.org/abs/1912.05909) | homography fit (`cv2.USAC_MAGSAC`) |
| 4 | E. Xie et al., "SegFormer: Simple and efficient design for semantic segmentation with transformers," NeurIPS 2021. [arXiv 2105.15203](https://arxiv.org/abs/2105.15203) | MiT encoder and MLP decoder (`wildfire/model.py`) |
| 5 | J. Zhang et al., "CMX: Cross-modal fusion for RGB-X semantic segmentation with transformers," IEEE T-ITS 24(12), 2023. [arXiv 2203.04838](https://arxiv.org/abs/2203.04838) | rectification (FRM) and fusion (FFM) modules (`vendor/cmx`) |
| 6 | K. He, J. Sun, X. Tang, "Single image haze removal using dark channel prior," IEEE TPAMI 33(12), 2011 | smoke cue (`haze_map`) and the visibility head's prior |
| 7 | K. Zuiderveld, "Contrast limited adaptive histogram equalization," Graphics Gems IV, 1994 | RGB CLAHE (`data.rgb_clahe`) |
| 8 | N. Abraham, N. M. Khan, "A novel focal Tversky loss function with improved attention U-Net for lesion segmentation," IEEE ISBI 2019. [arXiv 1810.07842](https://arxiv.org/abs/1810.07842) | focal-Tversky term on Active (A3, `focal_tversky_loss`) |
| 9 | A. K. Menon et al., "Long-tail learning via logit adjustment," ICLR 2021. [arXiv 2007.07314](https://arxiv.org/abs/2007.07314) | logit-adjustment decoding (Phase 0) |

**Related work cited in the report (background, not implemented).**

| # | Reference | Why it matters here |
|---|---|---|
| 10 | Q. Ha et al., "MFNet: Towards real-time semantic segmentation for autonomous vehicles with multi-spectral scenes," IROS 2017 | early RGB-thermal segmentation |
| 11 | Y. Huang et al., "Modality competition: What makes joint training of multi-modal network fail in deep learning? (Provably)," ICML 2022 | why fusion can ignore the weaker modality; motivates modality dropout (A4) |
| 12 | X. Peng et al., "Balanced multimodal learning via on-the-fly gradient modulation," CVPR 2022 | the same problem, another remedy |
| 13 | J. Tian et al., "Striking the right balance: Recall loss for semantic segmentation," ICRA 2022 | recall-oriented losses |
| 14 | L. Hoyer, D. Dai, L. Van Gool, "DAFormer: Improving network architectures and training strategies for domain-adaptive semantic segmentation," CVPR 2022 | cross-site segmentation; weight averaging and scale augmentation |

**Code, weights and libraries.**

| Type | Reference | Used for |
|---|---|---|
| Code | [XoFTR](https://github.com/OnderT/XoFTR) (Apache-2.0), [CMX](https://github.com/huaaaliu/RGBX_Semantic_Segmentation) (MIT) | vendored unchanged in `xoftr/vendor/` ([THIRD_PARTY.md](xoftr/THIRD_PARTY.md)) |
| Weights | `weights_xoftr_640.ckpt` from the XoFTR repository; [nvidia/mit-b0](https://huggingface.co/nvidia/mit-b0), [nvidia/mit-b2](https://huggingface.co/nvidia/mit-b2) | matcher; encoder initialisation (ImageNet) |
| Libraries | PyTorch, torchvision, timm, OpenCV, NumPy, Hugging Face Hub, safetensors, einops, yacs, tqdm, matplotlib, pytest | `xoftr/requirements.txt` |
