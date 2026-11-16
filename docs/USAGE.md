# Usage reference

Each entry point is a script under `xoftr/` run from the `xoftr` directory. Argument names below were taken from each script's `--help`
(all scripts returned a valid `--help`). Output locations are relative to the results folder (`output_root` in `local_config.json`) unless
noted. In Colab prefix commands with `!`. `--split` accepts `graminoid`, `canopy` or `both` where it is allowed.

Common to every `steps/` script: `--config FILE` (default `local_config.json`) and `--split`.

## Setup scripts

| Script | Arguments | Output |
|---|---|---|
| `check_setup.py` | `--workspace PATH` | `[ok]`/`[warn]`/`[fail]` lines for Python, packages, GPU, weights, dataset, checkpoint, free disk space; exit code 1 only for hard failures; installs and downloads nothing |
| `bootstrap.py` | `--skip-install` (do not pip install), `--backbones mit_b0,mit_b2` | `xoftr/weights/mit_*_imagenet.pth` and provenance JSON; `environment.json` |
| `steps/00_make_config.py` | `--workspace`, `--dataset-dir`, `--results-name`, `--quick`, `--epochs`, `--xoftr-epochs`, `--batch-size`, `--data-mode {drive,local}`, `--cache-on-drive`, `--cache-dir`, `--device`, `--out` | `local_config.json`; prints `[!]` for a missing dataset or checkpoint |

## Data and alignment

| Script | Arguments | Expected output |
|---|---|---|
| `steps/01_data.py` | `--split`, `--force` | audit printed (split counts, recovered thermal frames, image sizes, class pixel counts); `manifests/`; `progress/01_data__<split>.json` |
| `steps/02_match_pairs.py` | `--split`, `--weights {pretrained,finetuned}` | `match_cache/`, `matching_pairs/<signature>/<image>/{matches.npz,matches.csv,matches.jpg,registration.json}`, `preprocessed/<signature>/<image>/...` |
| `steps/03_finetune_xoftr.py` | `--split`, `--epochs` | `xoftr_finetune_<split>/{best.ckpt,last.ckpt,history.csv,done.json}` |
| `steps/04_registration_study.py` | `--split`, `--quick` | `registration_summary.csv`, per-variant `matching_pairs/` and `preprocessed/` |

## One experiment

`steps/05_train.py`, `steps/06_evaluate.py` and `steps/07_robustness.py` share these arguments (defaults come from the config):
`--model {rgb,thermal,early,cmx,cmx_gated}`, `--backbone {mit_b0,mit_b2}`, `--registration {xoftr,xoftr_fallback,xoftr_pooled,provided,rgb}`,
`--xoftr-weights {pretrained,finetuned}`, `--matching-clahe`, `--thermal-repr {color,gray_clahe}`, `--thermal-dropout P`, `--rgb-corruption P`,
`--batch-size N`, `--epochs N`. Use the same values across the three scripts for the same model.

| Script | Extra arguments | Output |
|---|---|---|
| `steps/05_train.py` | none | `<run>/{config.json,history.csv,history.json,best.pt,last.pt,train_done.json}` |
| `steps/06_evaluate.py` | `--save-predictions` | `<run>/alarm_thresholds.json`, `<run>/evaluation/test/{metrics.json,per_image.csv,confusion_matrix.csv,confusion_matrix.png,active_pr.json,smoldering_pr.json}`, predictions with the flag; `ablation_summary.csv` |
| `steps/07_robustness.py` | none | `<run>/evaluation/test_<corruption>_<level>_fixed_alignment/metrics.json`; `robustness_summary.csv` |

## Baseline and ablations

| Script | Arguments (besides `--config`, `--split`) | Output |
|---|---|---|
| `steps/10_baseline.py` | `--stage {train,evaluate,all}`, `--save-predictions`, `--allow-skip` | baseline run folder `<split>_rgb_provided_b0_color`; `ablation_state.json` |
| `steps/11_ablation_fusion.py` | the three above, `--fusion LIST`, `--backbones LIST` | one run folder per fusion model and encoder; `ablation_state.json`; `ablation_summary.csv` |
| `steps/12_ablation_registration.py` | the three above, `--quick` | one run folder per alignment variant |
| `steps/13_ablation_preprocessing.py` | the three above | run folder for `gray_clahe` |
| `steps/14_ablation_regularization.py` | the three above | run folders with thermal dropout off, RGB corruption off |

Use the same `--split` for steps 10-16 (the ablation split, default `graminoid`). `--stage train` trains and picks the winner by validation
mIoU; `--stage evaluate` scores the trained variants on the test site; `all` does both.

## Final runs, robustness, report, status

| Script | Arguments | Output |
|---|---|---|
| `steps/15_final_runs.py` | `--split`, `--stage`, `--ablation-split` | winner and baseline run folders with `evaluation/test/predictions/<image>/{labels.png,colour.png,overlay.jpg,uncertainty.png,regions.json}`; `ablation_state.json["final"]` |
| `steps/16_final_robustness.py` | `--split`, `--ablation-split` | robustness runs; `robustness_summary.csv` |
| `steps/17_report.py` | none | `ablation_summary.csv`, `robustness_summary.csv`, `FINAL_RESULTS.md` |
| `steps/18_export_results.py` | `--out`, `--max-file-mb` (default 5), `--examples N` (default 0), `--dry-run` | copies only values (CSV/JSON/MD/text, including `ABLATION_REPORT.md`) into `<repo>/published_results/<results folder>/` plus `_export_info.json`; never images, masks, checkpoints or matches |
| `status.py` | `--config` | table of step status, artifact counts, next command |
| `run_all.py` | `--config`, `--quick`, `--from N` | runs steps 1-17 in order, stops at the first failure |
| `run.py` | legacy single-run entry point (`download`, `audit`, `prepare`, `train`, `calibrate`, `evaluate`, `robustness`, `all`) | superseded by the step scripts |

## Run-folder names

`<split>_<model>_<registration>_<b0|b2>_<thermal_repr>` plus extras, e.g. `graminoid_cmx_gated_provided_b0_color`,
`graminoid_cmx_gated_xoftr_fallback_b0_color_weightsfinetuned`, `graminoid_cmx_gated_provided_b0_gray_clahe`,
`graminoid_cmx_gated_provided_b0_color_thermal_dropout0p0`. Built by `configure` in `xoftr/wildfire/study.py`.
