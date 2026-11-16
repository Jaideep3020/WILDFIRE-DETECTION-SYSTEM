# Verification performed

Environment: Linux, Python 3.13, PyTorch CPU. Tiny synthetic data only.

- `python -m pytest -q`: 20 passed, 1 skipped (the skipped test needs the real XoFTR checkpoint).
- The step-by-step test runs steps 2, 3, 4, 10-17, 5-7 and status.py in order, checks that step 11 refuses to run
  before step 10, that training can run in a separate stage from test evaluation, that finished steps are skipped
  on a rerun, and that matching pairs, pre-processed inputs, progress files, summaries, masks and overlays are written.
- The saved dataset audit stores relative paths and is restored on a different mount point; step 0 chooses laptop-friendly
  defaults off Colab; step 1 reuses a saved audit unless `--force`.
- XoFTR fine-tuning supervision was checked against a known image shift (coarse and fine ground truth).
- MiT-B2 weight-name conversion was checked structurally; the download itself was not possible in this environment.

Not performed: any run on a GPU, on the real HotSight data or XoFTR checkpoint, against Google Drive, or with real
Hugging Face downloads in this environment. No accuracy result is claimed.
