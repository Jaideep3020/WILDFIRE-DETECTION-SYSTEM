# wildfire: the library

Imported by every step, study and test. In the code graph this folder is the hub: the ablation studies, tests and steps all call into it,
while it touches the vendored XoFTR and CMX code only at their entry points.

| Module | Responsibility | Key names |
|---|---|---|
| `common.py` | Config loading and validation, allowed names, atomic JSON and checkpoint writes (retrying, safe on Drive) | `load_config`, `normalize_config`, `read_json`, `write_json`, `run_dir` |
| `dataset.py` | HotSight audit, ASCII mask decoding, homography lookup, portable paths, synthetic smoke/fog/dark, training crops, thermal representations | `build_manifest`, `TrainingDataset`, `training_smoke`, `palette_to_heat` |
| `registration.py` | XoFTR inference, homography fit and quality gate, per-frame-range pooling, fallbacks, the aligned-input cache | `XoFTRMatcher`, `estimate_homography`, `prepare_cache` |
| `xoftr_finetune.py` | XoFTR fine-tuning with homography-supervised ground truth, resumable | `finetune` |
| `model.py` | The segmentation model (modes rgb, thermal, early, cmx, cmx_gated, cmx_vis) and losses | `WildfireCMX`, `segmentation_loss`, `VisibilityGate`, `ThermalAuxHead` |
| `train.py` | Training loop, class weights, per-epoch tiled validation, checkpoints with full RNG state, EMA, resume | `train` |
| `inference.py` | Sliding-window tiled prediction | `predict_tiled` |
| `evaluate.py`, `metrics.py` | Scoring at full resolution, confusion matrices, PR curves, frame detection, alarm thresholds | `evaluate`, `summarize` |
| `study.py` | One-shot ablation machinery (steps 10–17): run naming, train/evaluate stages, carry-forward state, reports | `run_experiment`, `State` |
| `studies.py` | Shared helpers for the step-by-step studies in `ablations/` | `configure`, `run_seeds`, `StudyRecord`, `write_table` |
| `progress.py` | Per-step progress records and event log, with the git commit | |
| `match_export.py`, `preprocess_export.py` | Per-image matching pairs and pre-processed inputs written to the results folder | |
| `weights.py` | Download and name conversion of the MiT ImageNet weights | |
| `anomaly.py` | Optional thermal intensity-anomaly candidates (off by default) | |

More detail and diagrams: [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md). Every setting with its source line: [docs/HYPERPARAMETERS.md](../../docs/HYPERPARAMETERS.md).
