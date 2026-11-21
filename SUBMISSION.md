# Code submission: XoFTR-aligned RGB–thermal wildfire segmentation (CSD361)

This file is the entry point for the course submission. It lists what to install, where to get the data, and the
exact commands that produce every table and figure in the report (`report/paper.pdf`). The full technical guide is
[README.md](README.md).

## 1. What is in this repository

| Path | Contents |
|---|---|
| `xoftr/wildfire/` | the pipeline library: data loading and audit (`dataset.py`, `study.py`), XoFTR registration (`registration.py`, `match_export.py`, `xoftr_finetune.py`), models (`model.py`: RGB, early fusion, CMX, gated CMX, visibility-gated CMX), training (`train.py`), tiled inference (`inference.py`), evaluation and calibration (`evaluate.py`, `metrics.py`) |
| `xoftr/steps/` | numbered scripts of the original one-shot pipeline (config, data audit, matching, training, evaluation) |
| `xoftr/ablations/A1_baseline/` | study A1: vanilla RGB and vanilla RGB + thermal (early fusion), XoFTR matching pairs |
| `xoftr/ablations/A2_smoke_aware_fusion/` | study A2: alignment check, pipeline check, claim check (RGB reference vs proposed), visibility-head and gate diagnostics |
| `xoftr/ablations/phase0_measure.py` | Phase 0: calibrated-threshold, test-time scale, logit-adjustment, per-clip and region recall (no training) |
| `xoftr/vendor/` | vendored XoFTR (Apache-2.0) and CMX (MIT) code, see `xoftr/THIRD_PARTY.md` |
| `xoftr/tests/` | unit and integration tests on synthetic data (no dataset or GPU needed) |
| `report/` | the IEEE paper (`paper.tex`, `paper.pdf`), `make_figures.py`, `figures/`, `numbers.json` |
| `xoftr/ablations/RECALL_PLAN.md`, `xoftr/ablations/A2_smoke_aware_fusion/PLAN_V3.md` | the research plan for future work |

## 2. Requirements

- Python 3.10+ (runs used 3.11), Git.
- PyTorch 2 + torchvision, installed first from https://pytorch.org/get-started/locally/ (CUDA build for a GPU).
- `pip install -r requirements.txt` (NumPy, OpenCV, Pillow, timm, einops, yacs, huggingface-hub, safetensors, tqdm,
  matplotlib, pytest).
- An NVIDIA GPU for training (the reported runs used a laptop RTX 4060, 8 GB; one 15-epoch run takes about
  1–1.5 h plus 1–1.5 h of evaluation).
- To rebuild the PDF: any LaTeX distribution with IEEEtran, or Tectonic (`tectonic -X compile report/paper.tex`).

## 3. Data and weights (not included)

- **HotSight dataset** (original labelled `Data/` folder, about 12 GB):
  `hf download hotsightdataset/HotSight --repo-type dataset --local-dir workspace/HotSightDataset --include "Data/*"`
  (https://huggingface.co/datasets/hotsightdataset/HotSight).
- **XoFTR checkpoint** `weights_xoftr_640.ckpt` from https://github.com/OnderT/XoFTR, copied to `xoftr/weights/`.
- **MiT-B0 / MiT-B2 ImageNet weights**: downloaded and converted by `python xoftr/bootstrap.py --skip-install`.

Expected layout: `workspace/HotSightDataset/Data/...`; results are written to `workspace/results/`.

## 4. Reproducing the report

Run from `xoftr/` (the paths in the configuration are relative to it):

```bash
python check_setup.py --workspace ../workspace          # what is ready, what is missing
python -m pytest -q                                     # tests on synthetic data
python steps/00_make_config.py --workspace ../workspace --batch-size 4   # writes local_config.json
python steps/01_data.py --split graminoid               # dataset audit (official split, mask checks)
```

| Report item | Command (from `xoftr/`) | Output |
|---|---|---|
| Table III, Fig. 3 (XoFTR registration, smoke robustness) | `python ablations/A2_smoke_aware_fusion/check_alignment.py` | `workspace/results/studies/graminoid/A2_smoke_aware_fusion/ALIGNMENT.md`, `workspace/results/matching_pairs/` |
| Table IV rows A1 (vanilla RGB, early fusion), A1 smoke results | `python ablations/A1_baseline/run.py --split graminoid` | `workspace/results/S_graminoid_rgb_provided_b0_color_e15_af90e9c8/`, `..._early_provided_b0_color_e15_0bca7d1b/`, `studies/A1_baseline/comparison_table.md` |
| Table IV rows A2, Table V (stress tests), Fig. 4–6 | `python ablations/A2_smoke_aware_fusion/run.py --only rgb_ref proposed` | `workspace/results/S_graminoid_rgb_xoftr_pooled_b0_color_e15_s42_37e5d201/`, `..._cmx_vis_xoftr_pooled_b0_color_e15_s42_0aa85f76/`, `studies/graminoid/A2_smoke_aware_fusion/comparison_table.md` |
| Opacity-head check (smoke-map IoU) | `python ablations/A2_smoke_aware_fusion/diagnose_visibility.py --run <proposed run folder>` | `<run>/diagnose_visibility/VISIBILITY.md` |
| Table VI (gate-forcing ablation) | `python ablations/A2_smoke_aware_fusion/gate_test.py --run <proposed run folder> --test` | `<run>/gate_test/GATE_TEST.md`, `gate_test.json` |
| Table VII, Fig. 7–8 (Phase 0: threshold, scale, logit adjustment, per clip) | `python ablations/phase0_measure.py --run <rgb run folder> --run <proposed run folder>` | `workspace/results/phase0/<run>/PHASE0.md`, `phase0.json`, `maps/` |
| All figures and `numbers.json` | `python ../report/make_figures.py` | `report/figures/`, `report/numbers.json` |
| The PDF | `tectonic -X compile ../report/paper.tex` | `report/paper.pdf` |

Every number in the paper is read from these output files (most through `report/numbers.json`). Each run folder also
holds `config.json` (the exact settings), `history.json`/`history.csv` (per-epoch training log), `train_done.json`,
`best.pt`, and per-condition `evaluation/<condition>/metrics.json`, `confusion_matrix.csv` and `active_pr.json`.

Run names are a digest of the settings, so re-running a command with unchanged settings reuses finished work instead
of retraining. All runs are single runs with seed 42; differences below about 0.04 may be noise.

## 5. Notes

- The test site (Graminoid) is used only for reporting; checkpoints, thresholds and logit adjustment are chosen on
  validation.
- Results, checkpoints and dataset images are not committed to git.
- Third-party code and licences: `xoftr/THIRD_PARTY.md`.
