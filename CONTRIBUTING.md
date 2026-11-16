# Contributing and working on this repository

This guide is for you (or anyone working on the project) from any machine. Setup is in the [README](README.md#9-installation); `python xoftr/check_setup.py` checks a new machine.

## Principles
- **Git holds code only.** Never commit the dataset, model weights/checkpoints, results, caches, `local_config.json`,
  tokens or passwords (`.gitignore` blocks the usual paths; still check `git status` before committing).
- **Every change keeps the tests green:** `cd xoftr && python -m pytest -q`.
- **Say what was and was not run.** A change tested only on the synthetic test data should say so; do not report results that
  were not produced.

## Workflow
1. Update: `git pull` (or `git fetch` and rebase onto the shared branch).
2. Create a branch for your change: `git switch -c feature/<short-description>` (or `fix/...`, `docs/...`).
3. Make small, focused commits. Message style: an imperative summary under about 70 characters, then an optional body
   explaining why. Examples: `Add pooled homography registration`, `Fix tiled inference at image borders`.
4. Run the tests. Run the relevant step scripts if you touched pipeline behaviour (the quick test in the README).
5. Push the branch and open a pull request using the template; CI (`.github/workflows/tests.yml`) runs the tests on CPU.
6. Merge when green. The only branch at the time of writing is `claude/laughing-feynman-fymle4`; creating a `main` branch for
   stable releases and merging into it through pull requests is recommended.

## Reproducibility
- Record the commit used for a result: every `progress/*.json` file stores `code_version` (the short git commit).
- Do not edit `local_config.json` between steps of the same study; use a new `--results-name` for a different setup.
- Tag a commit (`git tag study-v1`) when you publish or report a set of results.

## Code conventions
- Python 3.10+, PEP 8, lines up to about 120 characters, docstrings on every step script (they are shown by `--help` and
  documented in the README).
- Step scripts stay thin: shared logic lives in `xoftr/wildfire/`; each step records progress with `progress.track(...)`.
- New model / alignment variant / ablation: add the name to `wildfire/common.py` (allowed values), the model to
  `wildfire/model.py`, the variant list to `wildfire/study.py`, a test in `xoftr/tests/test_pipeline.py`, and a line in the
  README tables.
- Notebook: clear all outputs before committing `xoftr/xoftr_pipeline.ipynb`; do not put tokens in cells.
- Keep third-party code under `xoftr/vendor/` unmodified where possible and record changes in `xoftr/THIRD_PARTY.md`.

## Before you push
```bash
python -m pytest -q   # from the repository root (or from xoftr/)
git status            # nothing under weights/, results*/, cache/, Data/, *.ckpt, *.pt
```
