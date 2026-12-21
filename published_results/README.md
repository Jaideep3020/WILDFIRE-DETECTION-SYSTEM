# Published results

Numbers only (CSV, JSON, Markdown) exported by [`xoftr/steps/18_export_results.py`](../xoftr/steps/18_export_results.py).
No images, masks, checkpoints or matches are ever copied here, so the folder stays small.

| Folder | Source | Meaning |
|---|---|---|
| `results_quicktest/` | the one-epoch quick test of the one-shot pipeline (steps 10–17) | proves every stage runs; **the scores are not meaningful** |

Inside each exported results folder: `ablation_summary.csv` (one row per run with `delta_*_vs_baseline`), `ABLATION_REPORT.md`
(the baseline and each ablation explained), `FINAL_RESULTS.md`, `ablation_state.json`, `progress/` and one folder per run with its
`config.json`, training history and `metrics.json`.

The step-by-step studies (A1 onward) export their own values into `xoftr/ablations/<study>/results/`; see
[`xoftr/ablations/README.md`](../xoftr/ablations/README.md). How to export and push results: README section 12.
