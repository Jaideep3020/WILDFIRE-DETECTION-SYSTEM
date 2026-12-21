# CSD361 – Introduction to Machine Learning: project submission

**XoFTR-Aligned RGB–Thermal Fusion for Wildfire Segmentation Under Smoke: Preliminary Results and a Failure Analysis
on HotSight**

This folder contains the final report, the complete source code, and the result files behind every number in the
report. This README explains what is where, what to install, where to download the data, and how to reproduce each
table and figure.

## 1. Contents

| Path | What it is |
|---|---|
| `deliverables/report/Final_Report_CSD361.pdf` | **The final report** (IEEE conference format, 8 pages) |
| `deliverables/report/Final_Report_CSD361.docx` | Editable Word version of the same report |
| `deliverables/report/paper.tex`, `deliverables/report/figures/` | LaTeX source and all figures of the report |
| `deliverables/report/make_figures.py` | Builds every figure and `deliverables/report/numbers.json` from the result files (no training) |
| `xoftr/wildfire/` | The pipeline library (commented): data loading and audit (`dataset.py`, `study.py`), XoFTR registration (`registration.py`, `match_export.py`), models (`model.py`), training (`train.py`), tiled inference (`inference.py`), evaluation and calibration (`evaluate.py`, `metrics.py`), configuration (`common.py`) |
| `xoftr/ablations/A1_baseline/` | Study A1: vanilla RGB and RGB + thermal early fusion |
| `xoftr/ablations/A2_smoke_aware_fusion/` | Study A2: alignment check, RGB reference vs. proposed model, visibility-head and gate diagnostics |
| `xoftr/ablations/A3_recall_recipe/` | Follow-up (not in the report): stronger RGB training recipe |
| `xoftr/ablations/phase0_measure.py` | Decoding rules, test-time scale, per-clip and region recall (no training) |
| `xoftr/steps/`, `xoftr/*.py` | Setup, configuration and dataset-audit scripts |
| `xoftr/config.json` | Default configuration (every hyperparameter) |
| `xoftr/vendor/` | Third-party code used unchanged: XoFTR (Apache-2.0) and CMX (MIT); see `xoftr/THIRD_PARTY.md` |
| `xoftr/tests/` | 60 automated tests on synthetic data (no dataset or GPU needed) |
| `results/` | **Result logs** of the runs in the report: per-run configuration, training history, evaluation metrics, confusion matrices, PR curves, study tables, diagnostics |
| `docs/FULL_GUIDE.md` | The complete technical guide to the pipeline |
| `requirements.txt`, `pytest.ini` | Python dependencies and test settings |

## 2. Requirements

- Python 3.10+ (experiments used 3.11) and an NVIDIA GPU for training (experiments used a laptop RTX 4060, 8 GB).
- PyTorch 2 + torchvision, installed first from https://pytorch.org/get-started/locally/ (CUDA build).
- `pip install -r requirements.txt` (NumPy, OpenCV, Pillow, timm, einops, yacs, huggingface-hub, safetensors, tqdm,
  matplotlib, pytest).

## 3. Data and pretrained weights (not included)

- **HotSight dataset** (labelled `Data/` folder, about 12 GB): https://huggingface.co/datasets/hotsightdataset/HotSight
  ```
  hf download hotsightdataset/HotSight --repo-type dataset --local-dir workspace/HotSightDataset --include "Data/*"
  ```
- **XoFTR checkpoint** `weights_xoftr_640.ckpt` from https://github.com/OnderT/XoFTR → copy to `xoftr/weights/`.
- **MiT-B0 ImageNet weights**: downloaded automatically by `python xoftr/bootstrap.py --skip-install`.

Expected layout: `workspace/HotSightDataset/Data/...`; new results are written to `workspace/results/`.

## 4. Running the pipeline

From the `xoftr/` folder:

```bash
python check_setup.py --workspace ../workspace                           # checks what is ready
python -m pytest -q                                                      # 60 tests on synthetic data
python steps/00_make_config.py --workspace ../workspace --batch-size 4   # writes local_config.json
python steps/01_data.py --split graminoid                                # dataset audit (official split)
```

| Report item | Command (from `xoftr/`) | Result files (copies in `results/`) |
|---|---|---|
| Table V, Fig. 3 (XoFTR registration) | `python ablations/A2_smoke_aware_fusion/check_alignment.py` | `studies/graminoid/A2_smoke_aware_fusion/ALIGNMENT.md` |
| Table VI rows A1 (RGB only, early fusion) | `python ablations/A1_baseline/run.py --split graminoid` | `runs/S_graminoid_rgb_provided_b0_color_e15_af90e9c8/`, `runs/S_graminoid_early_provided_b0_color_e15_0bca7d1b/` |
| Table VI rows A2, Table VII, Fig. 4–8, 11 | `python ablations/A2_smoke_aware_fusion/run.py --only rgb_ref proposed` | `runs/S_graminoid_rgb_xoftr_pooled_b0_color_e15_s42_37e5d201/`, `runs/S_graminoid_cmx_vis_xoftr_pooled_b0_color_e15_s42_0aa85f76/`, `studies/graminoid/A2_smoke_aware_fusion/comparison_table.md` |
| Table IV (smoke levels), smoke-map IoU | `python ablations/A2_smoke_aware_fusion/diagnose_visibility.py --run <proposed run folder>` | `runs/<proposed run>/diagnose_visibility/` |
| Gate-forcing results (Section V-C (5)) | `python ablations/A2_smoke_aware_fusion/gate_test.py --run <proposed run folder> --test` | `runs/<proposed run>/gate_test/` |
| Fig. 9–10, decoding and scale results (Section V-C) | `python ablations/phase0_measure.py --run <A2 RGB run> --run <proposed run>` | `phase0/<run>/PHASE0.md`, `phase0.json`, `CLIP_MISSES.md` |
| All figures and `numbers.json` | `python ../deliverables/report/make_figures.py` | `deliverables/report/figures/`, `deliverables/report/numbers.json` |

Each run folder in `results/runs/` holds `config.json` (exact settings), `history.json`/`history.csv` (per-epoch
training log), `train_done.json`, `alarm_thresholds.json` and, per evaluation condition, `evaluation/<condition>/`
with `metrics.json`, `confusion_matrix.csv`, `active_pr.json` and `per_image.csv`. Every number in the report is read
from these files (most through `deliverables/report/numbers.json`). Trained checkpoints (`*.pt`) are not included because of their
size; rerunning the commands above reproduces them.

## 5. Notes

- Train/validation site: Canopy; test site: Graminoid (never used for training or model selection). Checkpoints,
  alarm thresholds and logit adjustment are chosen on validation only.
- All runs are single runs with seed 42; differences below about 0.04 may be noise.
- Run names are a digest of the settings, so rerunning a command with unchanged settings reuses finished work.
