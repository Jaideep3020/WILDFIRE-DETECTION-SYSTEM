# Architecture

How the code is organised and how data flows through it. Every module named here exists under `xoftr/wildfire/` unless stated.
Numeric settings and their sources are in [HYPERPARAMETERS.md](HYPERPARAMETERS.md); commands are in [USAGE.md](USAGE.md).

## Data flow

```mermaid
flowchart TD
    DS[("HotSight Data/")] --> S1["steps/01_data.py - audit"]
    S1 --> AUD[("manifests/ saved audit")]
    DS --> S2["steps/02_match_pairs.py - XoFTR matches"]
    CK[("weights_xoftr_640.ckpt")] --> S2
    CK --> S3["steps/03_finetune_xoftr.py"]
    AUD --> S3
    S3 --> FT[("xoftr_finetune_split/best.ckpt")]
    FT --> S4["steps/04_registration_study.py"]
    S2 --> MC[("match_cache/ matches")]
    MC --> S4
    S2 --> ALN[("aligned cache + preprocessed/")]
    S4 --> ALN
    S4 --> RS[("registration_summary.csv")]
    ALN --> TR["steps/05_train.py and 10-14"]
    TR --> RUN[("run folders: best.pt, history.csv")]
    RUN --> EV["steps/06_evaluate.py and 15"]
    EV --> OUT[("metrics, masks, overlays")]
    RUN --> RB["steps/07_robustness.py and 16"]
    RB --> RBS[("robustness_summary.csv")]
    OUT --> REP["steps/17_report.py"]
    RBS --> REP
    RS --> REP
    REP --> FR[("ablation_summary.csv, FINAL_RESULTS.md")]
```

## Modules

| Module | Responsibility |
|---|---|
| `wildfire/common.py` | config validation (`normalize_config`), allowed model/registration/backbone names, atomic JSON/checkpoint writes with retry for Drive |
| `wildfire/dataset.py` | HotSight audit (`build_manifest`), strict ASCII mask decoding, supplied homography lookup, portable manifest paths, synthetic corruptions, `TrainingDataset` (crops, flips, corruption, thermal dropout), thermal representations |
| `wildfire/registration.py` | `XoFTRMatcher` (inference), homography fit and quality gate, per-frame-range pooling, fallbacks, the aligned-input cache (`prepare_cache`), registration summaries |
| `wildfire/xoftr_finetune.py` | XoFTR fine-tuning: homography-supervised coarse/fine ground truth, loss, validation by homography agreement, resumable training |
| `wildfire/model.py` | `WildfireCMX` (rgb / thermal / early / cmx / cmx_gated), `segmentation_loss` |
| `wildfire/train.py` | training loop, class weights, per-epoch tiled validation, checkpoints with full RNG state, resume |
| `wildfire/inference.py` | sliding-window tiled prediction |
| `wildfire/evaluate.py`, `metrics.py` | scoring on the original grid, confusion matrices, PR curves, frame-level detection, calibration, saved predictions |
| `wildfire/study.py` | ablation machinery: run naming, `run_experiment` (train / evaluate stages), `State` (carry-forward of winners), summaries, robustness, report |
| `wildfire/progress.py` | per-step progress records and event log (with the git commit) |
| `wildfire/match_export.py`, `preprocess_export.py` | per-image matching pairs and pre-processed inputs written to the results folder |
| `wildfire/weights.py` | download and name-conversion of the MiT ImageNet weights |
| `wildfire/anomaly.py` | optional thermal intensity-anomaly candidates; disabled by default |
| `vendor/xoftr`, `vendor/cmx` | third-party XoFTR model code and CMX encoder/fusion/decoder modules |

## Segmentation model

```mermaid
flowchart LR
    RGB["RGB crop 512x512"] --> E1["MiT encoder (RGB branch)"]
    TH["aligned thermal + valid mask + reliability"] --> E2["MiT encoder (thermal branch)"]
    E1 --> FRM["CMX rectification at each of 4 stages"]
    E2 --> FRM
    FRM --> FFM["CMX fusion (cross-attention) at each stage"]
    FFM --> DEC["SegFormer MLP decoder"]
    DEC --> LOG["5-class logits at input size"]
```

- Four stages with strides 4, 8, 16, 32 (feature maps 128, 64, 32, 16 for a 512 crop).
- `cmx`: the stage traversal of the vendored CMX code (`vendor/cmx/encoders/dual_segformer.py`), fed with the thermal image multiplied by the valid mask.
- `cmx_gated`: the stage traversal reimplemented in `wildfire/model.py` (`gated_features`); the thermal features, the rectification and the fusion output are blended with RGB through a gate = valid mask x alignment reliability, resampled to each stage's size.
- `rgb` / `thermal`: one branch runs (`single_stream`); the other branch's parameters exist but are unused.
- `early`: the RGB, thermal and valid-mask channels are stacked at the input of one encoder (7-channel stem).

## Ablation state machine

Steps 10-14 share `ablation_state.json` (written by `study.State`): the baseline is trained first; each later step reads the best
validation result so far (`best`, or `best_thermal` for the alignment and pre-processing steps), fixes that as the step's `origin` the
first time, trains the variants around it, and records `candidates`, `winner` and `trained`. A step requires the previous step's
`trained` flag unless `--allow-skip`. Step 15 reads `best` and trains it and the baseline on the requested splits.

## Persistence and resuming

| What | Where | Survives a Colab reset |
|---|---|---|
| results, progress, checkpoints, saved audit, raw matches | results folder (`<workspace>/results`) | yes (Drive) |
| aligned-input cache | `cache_root` (Colab local disk by default) | no (rebuilt from saved matches) |
| per-epoch training state | `<run>/last.pt` | yes |
