# Pipeline steps

One script per stage. Each prints what it does, records progress in `<results>/progress/`, skips finished work and refuses to run
out of order (`--allow-skip` overrides). Run from `xoftr/`, for example `python steps/01_data.py --split both`; `--help` lists every option.

| Step | Script | Purpose |
|---|---|---|
| 0 | `00_make_config.py` | Write `local_config.json` (workspace, epochs, batch size; `--quick` for the quick test) |
| 1 | `01_data.py` | Audit the dataset once: split counts, masks, homography ranges, file fingerprints |
| 2 | `02_match_pairs.py` | XoFTR matches for every image, match pictures, pre-processed inputs |
| 3 | `03_finetune_xoftr.py` | Fine-tune XoFTR on the training split (epoch 0 = pretrained reference) |
| 4 | `04_registration_study.py` | Compare alignment variants (`registration_summary.csv`) |
| 5 | `05_train.py` | Train one model, any configuration |
| 6 | `06_evaluate.py` | Calibrate thresholds on validation, score the test site |
| 7 | `07_robustness.py` | Re-score one model under fog, smoke, darkness, blur and thermal off |
| 10 | `10_baseline.py` | Baseline: RGB-only, MiT-B0 |
| 11 | `11_ablation_fusion.py` | Ablation A: fusion model × encoder |
| 12 | `12_ablation_registration.py` | Ablation B: alignment variant |
| 13 | `13_ablation_preprocessing.py` | Ablation C: thermal pre-processing |
| 14 | `14_ablation_regularization.py` | Ablation D: thermal dropout and RGB corruption |
| 15 | `15_final_runs.py` | Winner and baseline on both sites, masks saved |
| 16 | `16_final_robustness.py` | Robustness tests for the final models |
| 17 | `17_report.py` | `ablation_summary.csv`, `FINAL_RESULTS.md`, `ABLATION_REPORT.md` |
| 18 | `18_export_results.py` | Copy the numbers into `published_results/` and fill the README table |

`_experiment_args.py` holds the arguments shared by steps 5–7. Steps 10–14 share `ablation_state.json`, which carries each step's
validation winner forward. Full arguments: [docs/USAGE.md](../../docs/USAGE.md).
