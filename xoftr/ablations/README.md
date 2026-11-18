# Ablation studies

Each study is its own folder with its own script and README. Studies run **one at a time**, starting from a plain baseline. Each study starts from the setting the previous one carried forward, and adds one kind of change.

**Main metric: Active-fire recall.** A missed fire is the dangerous error. Recall is always reported next to Active precision, mIoU and Dice, so a recall gain bought with false alarms shows up. Choices use validation scores only.

| Study | Folder | Status |
|---|---|---|
| A1 | [`A1_baseline/`](A1_baseline/README.md): vanilla RGB-only baseline, vanilla RGB+thermal, XoFTR matching pairs | **done**: [results](A1_baseline/results/RESULTS.md) |
| A2 | Training hyperparameters (learning rate, batch size, crop size) | planned, written after A1's results are reviewed |
| A3 | Loss and class imbalance for recall (class weights, Dice, focal, Tversky, fire-centred crops) | planned |
| A4 | Pre-processing (thermal representation, working resolution) | planned |
| A5 | Fusion architecture (early, CMX, gated CMX) | planned |
| A6 | Alignment (XoFTR variants versus the dataset's homography) | planned |
| A7 | Robustness training (thermal dropout, RGB corruption; scored under smoke and fog) | planned |
| A8 | Encoder size (MiT-B0 → MiT-B2) | planned |
| A9 | Alarm threshold for a recall target (no training) | planned |
| Final | Best model versus baseline on both sites, full epochs, robustness sweep | planned |

The later studies are added one at a time, each in its own commit, once the previous study's results have been checked.

Outputs go to `<results>/studies/`:

| File | What it holds |
|---|---|
| `studies_state.json` | What each study ran and carried forward |
| `<study folder>/comparison_table.md` and `.csv` | One comparison table per study |

The trained runs themselves stay in `<results>/<run name>/`. Run names end in a digest of the training settings, so an identical setting is trained only once.

The shared code is in [`../wildfire/studies.py`](../wildfire/studies.py). The older one-shot ablation steps (`steps/10`–`17`) are unchanged and separate.
