# Documentation

Start with the top-level [README](../README.md). These pages go deeper; where they differ from the code, the code is authoritative.

| Page | Read it when you want to |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | understand how the modules fit together, the data flow and the model |
| [`USAGE.md`](USAGE.md) | see every script's arguments and outputs |
| [`HYPERPARAMETERS.md`](HYPERPARAMETERS.md) | look up any setting and the line of code that defines it |
| [`LOCAL_WINDOWS_SETUP.md`](LOCAL_WINDOWS_SETUP.md) | set the project up on a Windows laptop |
| [`FACTS_LEDGER.md`](FACTS_LEDGER.md) | check the facts the README was written from (a snapshot; may be out of date) |

## Archive

Background reading from the planning phase, kept for history:

- [`archive/01_pipeline_design.md`](archive/01_pipeline_design.md): first end-to-end design (FLAME 3 / FLAME2-DT era), superseded by the HotSight plan.
- [`archive/02_hotsight_pipeline.md`](archive/02_hotsight_pipeline.md): the HotSight-based plan. Some items (GAN pre-processing, Sigma, Mask2Former, DINOv2, pseudo-label training) are **not implemented**.

Claims tagged `[S]` or `[K]` in these notes were not verified against the original papers in this project; check them before citing.
