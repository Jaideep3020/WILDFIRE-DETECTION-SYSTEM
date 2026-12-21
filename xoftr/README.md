# xoftr: all the code

Run every command from this folder. The complete guide is the top-level [README.md](../README.md); how the modules fit
together is in [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).

| Path | What it holds |
|---|---|
| [`steps/`](steps/README.md) | The pipeline, one script per stage (00–18), run in order |
| [`wildfire/`](wildfire/README.md) | The library every script imports: data, alignment, model, training, evaluation |
| [`ablations/`](ablations/README.md) | The step-by-step studies A1–A4, Phase 0 and the thermal check |
| `tests/` | 67 automated tests on small synthetic data (no dataset or GPU needed): `python -m pytest -q` |
| `vendor/xoftr`, `vendor/cmx` | Third-party XoFTR and CMX model code, unchanged ([THIRD_PARTY.md](THIRD_PARTY.md)) |
| `xoftr_pipeline.ipynb` | Colab notebook, one cell per step |
| `config.json` | Default settings. Step 0 writes your own `local_config.json` (git-ignored) |
| `check_setup.py` | Checks Python, packages, GPU, weights, dataset and disk space, and says how to fix problems |
| `status.py` | Shows which steps have run, logged problems, the best result so far and the next command |
| `run_all.py` | Runs steps 1–4 and 10–17 in order (used by the quick test) |
| `bootstrap.py` | Installs requirements and downloads the MiT ImageNet weights |
| `run.py` | Legacy single-run entry point |
| `weights/` | Pretrained weights, created at run time, git-ignored |
| `VERIFICATION.md` | What was checked and how |

Quick start: `python check_setup.py`, then `python steps/00_make_config.py --quick`, `python run_all.py --quick`, `python status.py`.
