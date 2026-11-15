# HotSight + XoFTR + CMX: Colab ablation pipeline (v2)

## v2: step-by-step ablation (start here)

1. Open `xoftr/RUN_IN_COLAB.ipynb` in Colab (File > Open notebook > GitHub, or from Drive after cloning)
   on an L4 GPU. Cell 1 clones this repository into `MyDrive/WILDFIRE-DETECTION-SYSTEM` (or pulls updates)
   and runs from `MyDrive/WILDFIRE-DETECTION-SYSTEM/xoftr`. For a private repository, set `GITHUB_TOKEN` in cell 1.
2. Put `weights_xoftr_640.ckpt` in `MyDrive/` or in `xoftr/weights/` (without it, the registration study and
   step B are skipped and everything else still runs). `weights/` is not tracked by git.
3. First run with `QUICK_TEST = True` (a few minutes), then set it to `False`.

`ablate.py` runs the study and is safe to rerun after a disconnect. Order of work:

1. **Data**: copy HotSight from Drive to local disk once per session, audit every pair.
2. **Registration study** (needs the XoFTR checkpoint): pretrained XoFTR matches for **every image pair**
   (saved to `matching_pairs/`), XoFTR **fine-tuning** on the training split with homography supervision
   (`xoftr_finetune_<split>/`), then a quality table for pretrained / fine-tuned / pooled / CLAHE matching
   (`registration_summary.csv`).
3. **Baseline**: RGB-only MiT-B0. Every later run reports its difference from this baseline.
4. **Ablation steps** (winner by **validation** mIoU is carried forward; test scores never choose):

| Step | Factor | Variants |
|---|---|---|
| A | Fusion x encoder | {`rgb`, `thermal`, `early`, `cmx`, `cmx_gated`} x {MiT-B0, MiT-B2} |
| B | Registration | `xoftr`, `xoftr_fallback`, `xoftr_pooled`, fine-tuned fallback, fine-tuned pooled, CLAHE-before-matching (vs supplied homography) |
| C | Thermal pre-processing | `color` vs `gray_clahe` (grayscale + CLAHE + gradient) |
| D | Training regularisation | thermal dropout off; RGB corruption augmentation off |

5. **Final**: the winning configuration and the baseline on both held-out-site splits, masks/overlays saved,
   robustness tests (fog, smoke, dark, blur, missing thermal) for both.

Registration methods: `xoftr` = per-pair homography, thermal disabled when the fit is rejected;
`xoftr_fallback` = per-pair, else the supplied homography; `xoftr_pooled` = one homography per supplied
frame range fitted to the matches of all its frames, else supplied. `registration.weights` selects
`pretrained` or `finetuned` XoFTR. XoFTR fine-tuning selects its checkpoint on validation pairs by agreement
with the supplied homography; epoch 0 is the pretrained model, so the selected checkpoint is never worse
than pretrained on that measure. The supplied homographies are approximate, so this is domain adaptation,
not a gain in ground-truth accuracy.

Saved in `MyDrive/HotSightRuns/`: `registration_summary.csv`, `ablation_summary.csv` (with
`delta_*_vs_baseline` columns), `robustness_summary.csv`, `ablation_decisions.json`, `ablation_errors.csv`,
`FINAL_RESULTS.md`, `matching_pairs/`, `xoftr_finetune_<split>/`, and one folder per run (`history.csv`,
`best.pt`, `last.pt`, `evaluation/test/metrics.json`, `per_image.csv`, predictions for final runs).

`preprocessed/<signature>/<image>/` holds the aligned inputs for every image and registration variant
(set `exports.save_preprocessed` to false to skip). Masks and overlays are saved for the final and baseline
runs; add `--save-all-predictions` to save them for every experiment (roughly 1 GB per experiment).

Not included: GAN-based pre-processing, pseudo-label training, multiple seeds per experiment.

---

## Original notes (single-run pipeline)

Open **RUN_IN_COLAB.ipynb** in Google Colab and select a GPU runtime. The notebook
mounts Drive, extracts this project into `/content/wildfire_colab`, runs setup,
downloads the original labelled dataset, prepares registration, trains, calibrates
on validation, evaluates the held-out test split and previews saved segmentation.

## Included

- Original HotSight download with a recorded Hugging Face revision; no preview-Parquet training.
- Official burn-held-out CSV splits, strict mask decoding and recovered-IR selection.
- Frozen XoFTR-640 with bundled checkpoint; original-coordinate IR-to-RGB homographies.
- Matching-pair NPZ/CSV files, correspondence-line JPEGs and registration reports saved incrementally in Drive.
- Supplied-homography and RGB-only registration baselines.
- Official CMX MiT-B0 rectification/fusion and MLP decoder modules.
- `cmx_gated`: explicitly modified CMX with validity/reliability weighting and RGB fallback.
- ImageNet MiT-B0 initialization for both encoders; decoder/fusion trained on HotSight.
- Cropped training, full-image tiled validation, epoch-boundary resume and best checkpoint selection.
- Five-class scores, confusion matrices, approximate pixel PR curves and frame-level fire metrics.
- Original-grid masks (IDs **1..5**), colour masks, overlays, entropy images and region JSON.
- Synthetic corruption tests with either fixed alignment or freshly recomputed XoFTR alignment.
- Optional conservative grayscale intensity-anomaly candidates (disabled until verified).

No pretrained HotSight segmentation checkpoint is claimed. You must train before
evaluating. Initial predictions from an untrained decoder are not useful fire detection.

## Quick start

1. Upload `wildfire_colab.zip` to `MyDrive/wildfire_colab.zip`.
2. Upload/open `RUN_IN_COLAB.ipynb` in Colab and select GPU.
3. Run notebook cells in order. Change the Drive ZIP path in cell 1 if necessary.
4. Results persist under `MyDrive/HotSightRuns/<run_name>/`.

The ZIP already includes XoFTR-640 and the converted ImageNet MiT-B0 weights.
If MiT-B0 weights are missing, `bootstrap.py` downloads `nvidia/mit-b0`, records its
revision and hash, converts names to the CMX layout, and requires complete encoder coverage.
The XoFTR checkpoint is the one supplied in your local XoFTR-main folder.
Keep the vendor licenses and THIRD_PARTY.md with redistributed copies.

The notebook uses **Colab's existing torch/torchvision CUDA installation**. It does
not replace it with a CPU build or install the obsolete original Lightning stack.
If package installation asks for a runtime restart, restart before proceeding.

## Pipeline commands

Run from this project directory after `python bootstrap.py`:

```bash
python run.py download --config local_config.json
python run.py audit --config local_config.json
python run.py prepare --config local_config.json
python run.py train --config local_config.json
python run.py calibrate --config local_config.json
python run.py evaluate --config local_config.json
```

`python run.py all --config local_config.json` runs these stages in order.
After interruption use `train --resume` (or `all --resume`). Resume starts at the
last completed epoch and restores optimizer, scheduler, scaler and RNG state.
It does not resume halfway through an epoch. Use the same config and dataset revision.

For evaluation without retraining, use `evaluate --checkpoint /path/to/best.pt`.
The checkpoint must belong to the same model and held-out split.

## Data and dimensions

Original RGB: 2688 x 1512 colour PNG. Thermal: 640 x 360 colourized/recovered PNG,
upscaled onboard from the detector. Masks: ASCII digits 1..5, one digit per RGB pixel.
The code maps IDs to 0..4 internally; exported label PNGs restore 1..5.

| ID | Class |
|---|---|
| 1 | Active |
| 2 | Smoldering |
| 3 | Warm |
| 4 | Background |
| 5 | Unknown |

Unknown is trained and scored. Only synthetic padding uses ignore ID 255.
Warm means visibly burned material without visible flames/smoke, not a Celsius band.

XoFTR defaults to 640 longest side (640 x 360 for these frames), one grayscale
channel. CMX sees three-channel RGB and three-channel thermal representations,
normalized independently with ImageNet channel constants; this is image processing,
not radiometric calibration. Matching and segmentation images are separate copies.

For Colab, default working resolution is **1344 x 756**, with 512 x 512 crops and
384-pixel inference stride. Evaluation upsamples probability maps and scores against
the ORIGINAL 2688 x 1512 masks. Set `data.working_long_side=0` before preparation
and use a new run name for a native-resolution experiment. Native resolution costs
more disk/time and does not recover extra thermal sensor detail.

## Configuration and experimental controls

- `split`: `graminoid` (427/69/455) or `canopy` (406/49/496).
- `registration.method`: `xoftr`, `provided`, or `rgb`.
- `model.name`: `cmx_gated`, `cmx` (unmodified CMX backbone with masked IR input), or `rgb`.
- `registration.clahe`: optional matching-only ablation; off by default.
- `registration.ransac_threshold_px`: in ORIGINAL RGB pixels.
- Quality thresholds are initial heuristics, NOT calibrated reliability probabilities.
- XoFTR failure produces zero thermal validity; it never silently substitutes the reference H.
- Supplied matrices are comparison references, not perfect geometric ground truth.
- The reported reference-grid disagreement is NOT independent landmark accuracy.
- `training.thermal_dropout` teaches the gated model to operate without thermal input.
- `rgb` uses the MiT RGB stages and an MLP decoder; unused thermal parameters remain instantiated.
- `cmx_gated` is an extension, not a reproduction of published CMX benchmark numbers.
- Gating suppresses thermal features before cross-modal interaction. Full-image zero validity
  makes output independent of thermal input. Partial-footprint attention can still propagate
  contextual information spatially; it is not a claim of mathematically isolated RGB pixels.

Separate run names are required for different configs. Prepared cache signatures include
source content hashes, registration settings and checkpoint hash. Re-audit if input files
change. After a Colab VM reset, download and prepare again; Drive checkpoints survive.
Pin `dataset_revision` to the SHA from `download_provenance.json` when reproducing a run.

## Evaluation outputs

```
<output_root>/<run_name>/
  config.json, data_manifest.json
  matching_pairs/<cache_signature>/
    index.json
    <sample_id>/
      matches.npz, matches.csv, matches.jpg, registration.json
  best.pt, last.pt
  history.json, history.csv, last_validation.json
  alarm_thresholds.json
  evaluation/test/
    metrics.json
    per_image.csv
    confusion_matrix.csv, confusion_matrix.png
    active_pr.json, smoldering_pr.json
    class_mapping.json
    predictions/<sample_id>/
      labels.png, colour.png, overlay.jpg, uncertainty.png
      regions.json
      probabilities.npz                  # optional, large
      anomaly_native_ir.png, anomaly_rgb.png  # only when available
```

`matches.npz` contains every XoFTR correspondence (`rgb`, `ir`, `confidence`).
CSV coordinates use the ORIGINAL image sizes, not the resized matching inputs.
`matches.jpg` draws the 150 highest-confidence correspondences by default; it is a
preview only. Green lines meet the fitted homography's residual threshold; orange
lines do not, or cannot be assessed. Neither is an independently verified ground-truth
correspondence. Rejected registrations are saved too. Each sample is exported as it
finishes, so completed Drive exports survive a later session interruption.

Dataset images and aligned training caches stay on `/content` for faster training.
These local files disappear when the Colab VM is reset; re-download/re-prepare them.
Drive's matching-pair exports, checkpoints and segmentation outputs persist. The
exported matches are research results; this version rebuilds the training cache after
a VM reset instead of automatically restoring it from the matching-pair exports.

Confusion rows=true and columns=predicted. Macro scores exclude classes absent from
both truth and predictions; undefined ratios are JSON null. Dice and pixel F1 have
the same definition. The fixed supplied-homography footprint is used for comparable
overlap scores across registration methods. Failed registrations are retained in scores.

PR curves use a bounded-memory 1000-bin approximation. `calibrate` selects pixel
thresholds on validation only; region-size filtering is separately configured. Frame
detection F1 is NOT object-detection AP. Regions are connected pixel components, not
annotated object instances. No GPS coordinates or square-metre burned area are inferred.
Entropy maps are not calibrated correctness probabilities. Timings cover segmentation
only; registration is precomputed and reported separately in per-frame cache JSON.

## Robustness and anomaly analysis

```bash
python run.py robustness --config local_config.json --corruption fog --severity 0.3
python run.py robustness --config local_config.json --corruption fog --severity 0.3 --full-pipeline
```

The first holds registration fixed; the second reruns matching on degraded RGB.
Supported synthetic stressors: fog-like contrast veil, darkening, blur. These are
controlled image corruptions, not a physical atmospheric model or proof of real-fog
robustness. The clean test labels are retained for these corruption experiments.
Real obscuration/Unknown evaluation needs appropriately annotated observations.

Anomaly analysis is disabled by default because grayscale conversion of an arbitrary
thermal colour palette does not preserve heat ordering. Enable only after verifying
the representation: `anomaly.enabled=true`, `representation="verified_grayscale"`.
The code also checks near-equal channels and otherwise marks anomaly analysis unavailable.
Polarity/monotonicity must be verified by the researcher; equal channels alone cannot prove it.
Candidates use local median contrast and a robust residual-scale approximation.
They NEVER override the semantic mask. Heated rocks and soil need verified hard-negative
examples; this code does not claim a trained hot-rock classifier.

## Validation and limitations

Run `python -m pytest -q`. Tests include ASCII mask IDs, transformation direction,
Unknown scoring, thermal-fallback independence, tiled edges, real XoFTR checkpoint
inference, and a synthetic training/resume/calibration/export cycle.

The pipeline is research software. Local CPU tests do not establish full HotSight
accuracy, Colab GPU throughput or field reliability. Train and evaluate both official
partitions before drawing comparative claims. Start with supplied-homography or RGB
baselines to distinguish registration issues from segmentation issues.

Sources: [HotSight](https://huggingface.co/datasets/hotsightdataset/HotSight),
[XoFTR](https://github.com/OnderT/XoFTR),
[CMX](https://github.com/huaaaliu/RGBX_Semantic_Segmentation),
[MiT-B0](https://huggingface.co/nvidia/mit-b0).
