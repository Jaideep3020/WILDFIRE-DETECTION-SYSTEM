# Ablation studies

Each study is its own folder with its own script and README. Studies run **one at a time**, starting from a plain baseline. Each study starts from the setting the previous one carried forward, and adds one kind of change.

**Main metric: Active-fire recall.** A missed fire is the dangerous error. Recall is always reported next to Active precision, mIoU and Dice, so a recall gain bought with false alarms shows up. Choices use validation scores only.

**Scoring rules for every study:**
- **Checkpoint:** each run keeps the checkpoint with the best validation Active recall, as long as Active precision is at least 0.3.
- **Two recalls:** pixel recall (how much of the fire is outlined) and frame recall (was the fire noticed).
- **Seeds:** each setting can be trained with several seeds (`studies.seeds` / `--seeds`), and tables show the mean ± spread.
- **Directions:** each study can run in both directions (`--split both`), with a separate record per held-out site.

See [`A1_baseline/README.md`](A1_baseline/README.md#how-the-runs-are-scored-and-chosen).

| Study | Folder | Status |
|---|---|---|
| A1 | [`A1_baseline/`](A1_baseline/README.md): vanilla RGB-only baseline, vanilla RGB+thermal, XoFTR matching pairs | **done** ([results](A1_baseline/results/RESULTS.md)); re-analysed under the new scoring rules from the same data with `reanalyse.py`, no retraining. Extra seeds and the Canopy direction are optional. |
| A2 | [`A2_smoke_aware_fusion/`](A2_smoke_aware_fusion/README.md): robust detection under smoke and low visibility. RGB-only CLAHE, XoFTR alignment (pooled, checked at hand-clicked landmarks), smoke/darkness/scale training, and CMX fusion with a smoke-supervised visibility gate (`cmx_vis`). Chosen by validation Active recall under smoke | **written and tested, not run yet**: start with `check_alignment.py` and `check_pipeline.py` |
| (later) | Training hyperparameters (learning rate, batch size, crop size) | planned |
| A3 | Loss and class imbalance for recall (class weights, Dice, focal, Tversky, fire-centred crops) | planned |
| A4 | Pre-processing (thermal representation, working resolution) | planned |
| A5 | Fusion architecture (early, CMX, gated CMX) | planned |
| A6 | Alignment (XoFTR variants versus the dataset's homography) | planned |
| A7 | Robustness training (thermal dropout, RGB corruption; scored under smoke and fog) | planned |
| A8 | Encoder size (MiT-B0 → MiT-B2) | planned |
| A9 | Alarm threshold for a recall target (no training) | planned |
| Final | Best model versus baseline on both sites, full epochs, robustness sweep | planned |

The later studies are added one at a time, each in its own commit, once the previous study's results have been checked.

Outputs go to `<results>/studies/<split>/` (`<split>` is the held-out site: `graminoid` or `canopy`):

| File | What it holds |
|---|---|
| `studies_state.json` | What each study ran and carried forward, for this held-out site |
| `<study folder>/comparison_table.md` and `.csv` | One comparison table per study |

The trained runs themselves stay in `<results>/<run name>/`. Run names contain the seed (`_s42_`) and end in a digest of the training settings, so an identical setting with the same seed is trained only once. Results from the first A1 run (before seeds and per-split folders) sit directly in `<results>/studies/` and are not read any more.

The shared code is in [`../wildfire/studies.py`](../wildfire/studies.py). The older one-shot ablation steps (`steps/10`–`17`) are unchanged and separate.
