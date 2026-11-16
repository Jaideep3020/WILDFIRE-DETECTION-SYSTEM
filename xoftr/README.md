# HotSight RGB-thermal segmentation: XoFTR alignment + CMX fusion (Colab)

Every stage is a **separate script** in `steps/`. Each one saves its results to the results folder on Drive,
records its progress there (`progress/`, `progress_log.csv`), and can be rerun safely: finished work is skipped,
interrupted training resumes from the last finished epoch. `python status.py` shows what has run and what to run next.

Code status: checked on tiny synthetic data on CPU (the full step-by-step run, resume and skip behaviour, and the
dependency checks between steps). It has **not** been run on a GPU, on the real HotSight data, or against Google
Drive. Run the quick test first (below); no accuracy result is claimed.

## Setup (once per Colab session)

Use an L4 GPU runtime. Keep these in Drive (this repo does not contain them):

- `MyDrive/Stego-Chaos/XOFTR/HotSightDataset/` (contains `Data/`)
- `MyDrive/Stego-Chaos/XOFTR/weights_xoftr_640.ckpt`

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone --branch claude/laughing-feynman-fymle4 --single-branch https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.git /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM
%cd /content/drive/MyDrive/WILDFIRE-DETECTION-SYSTEM/xoftr
!mkdir -p weights && cp /content/drive/MyDrive/Stego-Chaos/XOFTR/weights_xoftr_640.ckpt weights/
!python bootstrap.py
```

To update later: `!git pull` in the `xoftr` folder. If the folder exists, skip `git clone`.
Other paths: pass `--workspace` / `--dataset-dir` to step 0. **Notebook: `xoftr_pipeline.ipynb`** (open from GitHub in Colab; its cells run the same steps below).
By default HotSight is **read directly from Drive**; nothing is copied. Use step 0 `--data-mode local` to copy it to the
Colab disk instead (faster reads, repeated after every reset) and `--cache-on-drive` to keep the aligned cache on Drive.

## Steps, in order

Run each command as a Colab cell (`!python ...`). After any step, `!python status.py` shows progress.
`--split both` means graminoid and canopy (the two official burn-held-out splits). For the quick test use
`--split graminoid` everywhere and add the `--quick` flags shown.

| Step | Script | What it does | Needs | Main output (in the results folder) |
|---|---|---|---|---|
| 0 | `steps/00_make_config.py` | writes `local_config.json` (paths, epochs) | - | `local_config.json` |
| 1 | `steps/01_data.py` | audits splits, masks, homographies of the data on Drive (saved, restored after resets) | 0 | `manifests/`, local manifest; `progress/` |
| 2 | `steps/02_match_pairs.py` | XoFTR matching pairs for **every image** + basic alignment | 1, checkpoint | `matching_pairs/`, `preprocessed/`, `match_cache/` |
| 3 | `steps/03_finetune_xoftr.py` | fine-tunes XoFTR on the training split | 1, checkpoint | `xoftr_finetune_<split>/` |
| 4 | `steps/04_registration_study.py` | alignment variants and their quality table | 1, 3 | `registration_summary.csv` |
| 10 | `steps/10_baseline.py` | baseline: RGB-only, MiT-B0 | 1 | run folder, `ablation_state.json` |
| 11 | `steps/11_ablation_fusion.py` | ablation A: fusion model x encoder | 10 | run folders, `ablation_summary.csv` |
| 12 | `steps/12_ablation_registration.py` | ablation B: alignment variant | 11, 3 | run folders |
| 13 | `steps/13_ablation_preprocessing.py` | ablation C: thermal pre-processing | 12 | run folders |
| 14 | `steps/14_ablation_regularization.py` | ablation D: thermal dropout / RGB corruption | 13 | run folders |
| 15 | `steps/15_final_runs.py` | winner + baseline on both sites; masks and overlays saved | 10-14 | `<run>/evaluation/test/predictions/` |
| 16 | `steps/16_final_robustness.py` | fog, smoke, dark, blur, thermal-off tests | 15 | `robustness_summary.csv` |
| 17 | `steps/17_report.py` | tables and `FINAL_RESULTS.md` | any | `FINAL_RESULTS.md` |

Single-experiment tools (any configuration, no ablation bookkeeping): `steps/05_train.py`, `steps/06_evaluate.py`,
`steps/07_robustness.py`. Optional: `python run_all.py [--quick] [--from N]` runs the steps above in order and
stops at the first failure.

### Quick test (about an hour; confirms every step runs)

```python
!python steps/00_make_config.py --quick
!python steps/01_data.py --split graminoid
!python steps/02_match_pairs.py --split graminoid
!python steps/03_finetune_xoftr.py --split graminoid
!python steps/04_registration_study.py --split graminoid --quick
!python steps/10_baseline.py
!python steps/11_ablation_fusion.py --fusion rgb,cmx_gated --backbones mit_b0
!python steps/12_ablation_registration.py --quick
!python steps/13_ablation_preprocessing.py
!python steps/14_ablation_regularization.py
!python steps/15_final_runs.py --split graminoid
!python steps/16_final_robustness.py --split graminoid
!python steps/17_report.py
!python status.py
```

Results go to `.../XOFTR/results_quicktest/`. One-epoch scores will be poor; this only checks that nothing breaks.

### Full study

```python
!python steps/00_make_config.py
!python steps/01_data.py --split both
!python steps/02_match_pairs.py --split both
!python steps/03_finetune_xoftr.py --split both
!python steps/04_registration_study.py --split both
!python steps/10_baseline.py
!python steps/11_ablation_fusion.py
!python steps/12_ablation_registration.py
!python steps/13_ablation_preprocessing.py
!python steps/14_ablation_regularization.py
!python steps/15_final_runs.py --split both
!python steps/16_final_robustness.py --split both
!python steps/17_report.py
```

Results go to `.../XOFTR/results/`. This trains about 20 models (half on MiT-B2) and takes many hours on an L4,
likely more than one session. Steps 10-14 all use the graminoid site to choose settings (use the same `--split`
in all of them); step 15 then evaluates the winner on both sites.

## How to verify each step

| After step | Check |
|---|---|
| 0 | the printed paths exist; no `[!]` warnings |
| 1 | `01_data` status `done`; the printed audit shows 427/69/455 (graminoid) or 406/49/496 (canopy) train/val/test frames and the recovered-thermal count |
| 2 | `matching_pairs/<signature>/<image>/matches.jpg` exists for every image (status shows the count); the printed summary has accepted frames and a median disagreement in pixels |
| 3 | `xoftr_finetune_<split>/history.csv`: epoch 0 is the pretrained model; `selected=True` marks the kept checkpoint; `done.json` exists |
| 4 | `registration_summary.csv` has one row per variant; lower `median_disagreement_with_supplied_px` and more accepted frames are better, with the caveat below |
| 10-14 | each run folder has `history.csv` (every epoch) and `train_done.json`; `ablation_state.json` lists candidates and the winner per step by validation mIoU |
| 15 | `ablation_summary.csv` has rows with `delta_*_vs_baseline` columns; open a few `overlay.jpg` files in `<run>/evaluation/test/predictions/<image>/` |
| 16 | `robustness_summary.csv` has rows for fog, smoke, dark, blur, `thermal_off` |
| any | `ablation_errors.csv` should not exist; each row is a failed or skipped experiment with its reason |

## Ablation logic

Each ablation step varies one factor around the best setting so far, and the variant with the best
**validation** mIoU is carried forward (saved in `ablation_state.json`). Test scores are reported but never used to
choose. Every run is compared with the baseline (RGB-only, MiT-B0) in `ablation_summary.csv`.
Steps 11-14 take `--stage train` (train and choose the winner), `--stage evaluate` (score on the test site) or
`--stage all` (default), so training and test scoring can be run separately. Add `--save-predictions` to save masks
and overlays for every variant (roughly 1 GB each); final runs always save them. A step refuses to run before the
step it depends on unless `--allow-skip` is given.

Fusion models: `rgb`, `thermal`, `early` (RGB + thermal + valid mask stacked), `cmx` (official CMX modules),
`cmx_gated` (CMX with validity/reliability gating, an extension, not a published CMX result). Encoders: MiT-B0, MiT-B2
(ImageNet weights downloaded by `bootstrap.py`). Registration methods: `provided` (dataset homography), `rgb` (no
thermal), `xoftr` (per image; thermal off if the fit fails), `xoftr_fallback` (else dataset homography),
`xoftr_pooled` (one homography per dataset frame range from all its matches, else dataset homography);
`--xoftr-weights finetuned` selects the fine-tuned XoFTR.

## Resuming after a Colab reset

Kept on Drive: the dataset (read in place), results, progress, the audit (`manifests/`), `match_cache/`, checkpoints,
fine-tuned XoFTR and the code. Lost: the installed packages and the aligned-input cache on the Colab disk. So after a
reset: mount Drive, `%cd` to `xoftr`, `!git pull`, `!python bootstrap.py`, `!python steps/00_make_config.py [--quick]`
(same options as before), then rerun the step that was running. The audit is restored automatically (no step 1 rerun
needed in Drive mode); steps 2-4 rebuild the aligned cache from the saved matches, which re-reads the images from Drive.
In `--data-mode local`, rerun step 1 too (it copies the data again). Keep the same settings between sessions: a
changed config makes a resumed run fail with a "different configuration" error.

## Outputs

```
<results>/
  progress/<step>__<split>.json   status, timing and per-item results of every step
  progress_log.csv                one line per event
  ablation_state.json             winners and carry-forward bookkeeping
  registration_summary.csv        alignment quality per variant
  ablation_summary.csv            every evaluated run, with delta_*_vs_baseline columns
  robustness_summary.csv          scores under each corruption
  ablation_errors.csv             failed or skipped experiments (only if any)
  FINAL_RESULTS.md                readable summary
  match_cache/                    raw XoFTR matches (reused after a reset)
  matching_pairs/<sig>/<image>/   matches.npz, matches.csv, matches.jpg, registration.json
  preprocessed/<sig>/<image>/     rgb, aligned thermal, valid mask, CLAHE version, alignment overlay, info.json
  xoftr_finetune_<split>/         best.ckpt, last.ckpt, history.csv, done.json
  <run_name>/                     config.json, history.csv, best.pt, last.pt, alarm_thresholds.json,
                                  evaluation/test/{metrics.json, per_image.csv, confusion_matrix.*, predictions/<image>/...}
```

## Data and scoring notes

Original RGB 2688x1512; thermal 640x360 (upscaled from 160x120, colourised, not radiometric). Masks are ASCII digits
1..5: Active, Smoldering, Warm, Background, Unknown (internally 0..4; exported label PNGs use 1..5). Unknown is trained
and scored. Working resolution is 1344x756 with 512x512 crops, but scores are computed against the original masks.
Confusion rows are true classes. The supplied homographies are approximate (the dataset reports median 2 px, max
15 px control-point error), so "disagreement with the supplied homography" in `registration_summary.csv` is not
ground-truth error, and XoFTR fine-tuning adapts the matcher to the domain rather than proving better accuracy.
Frame-level detection F1 is not object-detection AP. Synthetic fog/smoke tests are stress tests, not evidence of
real-smoke robustness. Each experiment uses one seed, so small differences may be noise.

Third-party code and weights: see `THIRD_PARTY.md`. HotSight's licence was not yet published when this was written;
check the dataset card before redistributing anything derived from it.

`run.py` is the earlier single-run entry point (`download`, `audit`, `prepare`, `train`, `calibrate`, `evaluate`,
`robustness`); the step scripts above are the supported workflow.
