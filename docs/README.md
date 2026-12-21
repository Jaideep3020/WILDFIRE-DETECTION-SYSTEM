# Design notes

Background reading from the planning phase. These documents explain the reasoning behind the project; where they differ
from the code, the top-level [README](../README.md) and the code are authoritative.

- `archive/01_pipeline_design.md` - first end-to-end design (FLAME 3 / FLAME2-DT era). Superseded by the HotSight plan.
- `archive/02_hotsight_pipeline.md` - the HotSight-based plan: pre-processing options, GAN options, fusion models, XoFTR fine-tuning.
  Some items here (GAN pre-processing, Sigma, Mask2Former, DINOv2, pseudo-label training) are **not implemented**.

Claims tagged `[S]` or `[K]` in these notes were not verified against the original papers in this project; check them
before citing.
- `ARCHITECTURE.md`, `HYPERPARAMETERS.md`, `USAGE.md` - how the code is organised, every setting with its source line, every script's arguments. Kept in sync with the code.
- `FACTS_LEDGER.md` - a snapshot of the facts the README was written from (path:line); may be out of date.
