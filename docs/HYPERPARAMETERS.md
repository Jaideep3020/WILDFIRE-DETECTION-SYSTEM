# Hyperparameters

Every value below is read from the code or configuration with its source (`path:line`). All of them are **defaults in code/config**:
no run has produced reported results in this repository, so none are "used in reported results". Paths are relative to the repository root.
Settings in `xoftr/config.json` are copied by `xoftr/steps/00_make_config.py` into `local_config.json`, which the steps read.

## Model

| Parameter | Value | Description | Defined in |
|---|---|---|---|
| `model.name` | `cmx_gated` (allowed: rgb, thermal, early, cmx, cmx_gated) | which fusion model | `xoftr/config.json:39`, `xoftr/wildfire/common.py:63` |
| `model.backbone` | `mit_b0` (allowed: mit_b0, mit_b2) | MiT encoder size | `xoftr/config.json:40`, `xoftr/wildfire/common.py:64` |
| `model.decoder_dim` | 256 | SegFormer decoder embedding width | `xoftr/config.json:41`, `xoftr/wildfire/model.py:26` |
| `model.pretrained` | true | initialise encoders from ImageNet MiT weights | `xoftr/config.json:42` |
| number of classes | 5 | Active, Smoldering, Warm, Background, Unknown | `xoftr/wildfire/model.py:25` |
| decoder dropout | 0.1 | `Dropout2d` before the classifier | `xoftr/vendor/cmx/decoders/MLPDecoder.py:26` |
| MiT-B0 | dims [32,64,160,256], heads [1,2,5,8], depths [2,2,2,2], spatial reduction [8,4,2,1], MLP ratio 4, drop path 0.1 | encoder definition | `xoftr/vendor/cmx/encoders/dual_segformer.py:473-478` |
| MiT-B2 | dims [64,128,320,512], heads [1,2,5,8], depths [3,4,6,3], spatial reduction [8,4,2,1], MLP ratio 4, drop path 0.1 | encoder definition | `xoftr/vendor/cmx/encoders/dual_segformer.py:489-494` |
| CMX rectification weights | lambda_c = 0.5, lambda_s = 0.5 | strength of cross-stream channel / spatial rectification | `xoftr/vendor/cmx/net_utils.py:50` |
| CMX fusion heads | per stage = encoder heads [1,2,5,8] | cross-attention heads | `xoftr/vendor/cmx/encoders/dual_segformer.py:328-331` |
| `early` input | 7 channels (RGB, thermal, valid mask); 7x7 conv, stride 4; initialised from the RGB patch embedding, thermal weights x0.1, mask channel 0 | early-fusion stem | `xoftr/wildfire/model.py:29-38` |
| gate | valid mask x reliability clamped to [0,1], area-resampled per stage | `cmx_gated` thermal scaling | `xoftr/wildfire/model.py:92,111` |

Instantiated parameter counts (computed by importing the models with `pretrained=False`; both branches are always instantiated):
MiT-B0 rgb/thermal/cmx/cmx_gated 11,192,013 and early 11,203,021; MiT-B2 rgb/thermal/cmx/cmx_gated 65,511,821 and early 65,533,837.
The `rgb` and `thermal` models leave the other branch unused at run time but it is counted here.

## Optimisation

| Parameter | Value | Description | Defined in |
|---|---|---|---|
| optimiser | AdamW | | `xoftr/wildfire/train.py:67` |
| `training.learning_rate` | 6e-5 | | `xoftr/config.json:48` |
| `training.weight_decay` | 0.01 | | `xoftr/config.json:49` |
| scheduler | cosine annealing, `T_max` = epochs | stepped once per epoch | `xoftr/wildfire/train.py:69` |
| `training.amp` | true | mixed precision (CUDA only) | `xoftr/config.json:51`, `xoftr/wildfire/train.py:70` |
| `training.gradient_clip` | 1.0 | global gradient-norm clip | `xoftr/config.json:52`, `xoftr/wildfire/train.py:103` |
| `training.dice_weight` | 0.5 | loss = weighted cross-entropy + 0.5 x Dice | `xoftr/config.json:50`, `xoftr/wildfire/model.py:122-133` |
| class weights | 1/sqrt(frequency), frequency floor 1e-4, divided by their mean, clipped to [0.2, 5.0] | counters class imbalance | `xoftr/wildfire/train.py:25-30` |
| ignored label | 255 (padding only) | Unknown is a trained class | `xoftr/wildfire/model.py:126` |

## Training schedule

| Parameter | Value | Description | Defined in |
|---|---|---|---|
| `training.epochs` | 40 (step 0 `--quick`: 1) | | `xoftr/config.json:46`, `xoftr/steps/00_make_config.py` |
| `training.batch_size` | 8 (MiT-B2 ablation variants: `max(1, batch_size // 2)`) | | `xoftr/config.json:47`, `xoftr/wildfire/study.py:84` |
| `training.early_stopping_patience` | 8 epochs without validation-mIoU gain | | `xoftr/config.json:55`, `xoftr/wildfire/train.py:87-89,134` |
| `seed` | 42 | Python/NumPy/PyTorch seeds; loader generator | `xoftr/config.json:2`, `xoftr/wildfire/train.py:62` |
| `data.num_workers` | 4 | data-loading workers | `xoftr/config.json:35` |
| model selection | best validation mIoU epoch | | `xoftr/wildfire/train.py` (best.pt) |

## Data and augmentation

| Parameter | Value | Description | Defined in |
|---|---|---|---|
| `data.working_long_side` | 1344 | long side after resizing (RGB 2688x1512 -> 1344x756) | `xoftr/config.json:30`, `xoftr/wildfire/dataset.py:185-187` |
| `data.crop_size` | 512 | training crop and inference tile | `xoftr/config.json:31` |
| `data.stride` | 384 | tiled-inference stride | `xoftr/config.json:32`, `xoftr/wildfire/inference.py:23` |
| `data.patches_per_image` | 4 | crops per image per epoch | `xoftr/config.json:33` |
| `data.fire_crop_probability` | 0.5 | probability a crop is centred on an Active/Smoldering pixel | `xoftr/config.json:34`, `xoftr/wildfire/dataset.py:269` |
| `data.thermal_repr` | `color` (alt. `gray_clahe`) | thermal input representation | `xoftr/config.json:36`, `xoftr/wildfire/common.py:65` |
| `gray_clahe` | channels [gray, CLAHE(clip 2.0, 8x8 tiles), Sobel(3x3) gradient magnitude] | | `xoftr/wildfire/dataset.py:239-242` |
| input normalisation | ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225] | | `xoftr/wildfire/dataset.py:195-196` |
| flips | horizontal 0.5, vertical 0.5 | | `xoftr/wildfire/dataset.py:276-278` |
| `training.rgb_corruption_probability` | 0.25 | random fog / dark / blur on RGB, severity U(0.1, 0.5) | `xoftr/config.json:54`, `xoftr/wildfire/dataset.py:282-283` |
| `training.thermal_dropout` | 0.15 | valid mask zeroed (thermal off) | `xoftr/config.json:53`, `xoftr/wildfire/dataset.py:284` |
| fog | `(1-s)*image + s*220` | uniform contrast veil | `xoftr/wildfire/dataset.py:222` |
| dark | `image*(1-s)` | | `xoftr/wildfire/dataset.py:224` |
| blur | Gaussian, sigma = max(0.1, 5s) | | `xoftr/wildfire/dataset.py:226` |
| smoke (tests and XoFTR fine-tuning only) | fractal-noise opacity `clip(1.6*s*density, 0, 0.97)`, airlight (205,205,210) | spatially varying plume | `xoftr/wildfire/dataset.py:210-220` |

## Alignment (XoFTR matching and homography)

| Parameter | Value | Description | Defined in |
|---|---|---|---|
| `registration.method` | `provided` (allowed: xoftr, xoftr_fallback, xoftr_pooled, provided, rgb) | | `xoftr/config.json:16`, `xoftr/wildfire/common.py:61` |
| `registration.weights` | `pretrained` (or `finetuned`) | XoFTR checkpoint to use | `xoftr/config.json:27` |
| `registration.checkpoint` | `weights/weights_xoftr_640.ckpt` | user-supplied | `xoftr/config.json:17` |
| `registration.resize` | 640 | longest side of the matching images; dimensions rounded down to multiples of 8, INTER_AREA | `xoftr/config.json:18`, `xoftr/wildfire/registration.py:40-43` |
| `registration.clahe` | false | CLAHE (clip 2.0, 8x8) on matching inputs | `xoftr/config.json:19`, `xoftr/wildfire/registration.py:38-39` |
| `min_matches / min_inliers` | 12 / 10 | quality gate | `xoftr/config.json:20-21` |
| `min_inlier_ratio / min_coverage` | 0.25 / 0.02 | quality gate (coverage = convex-hull fraction of the image) | `xoftr/config.json:22-23` |
| `ransac_threshold_px` | 6.0 | in original RGB pixels | `xoftr/config.json:24`, `xoftr/wildfire/registration.py:95-96` |
| homography fit | OpenCV `USAC_MAGSAC`, 10000 iterations, confidence 0.999 | | `xoftr/wildfire/registration.py:95-96` |
| `max_median_error_px` | 6.0 | quality gate and reliability scale | `xoftr/config.json:25`, `xoftr/wildfire/registration.py:112` |
| `max_sync_gap_s` | 0.1 | larger RGB-thermal time gap switches thermal off | `xoftr/config.json:26`, `xoftr/wildfire/registration.py:231` |
| plausibility | warped footprint area 0.005-4.0 of the RGB image, convex, not folded | | `xoftr/wildfire/registration.py:77` |
| reliability | `inlier_ratio x min(1, coverage/0.15) x exp(-error/max_median_error_px)` | fallback to the supplied homography is recorded as 0.5 | `xoftr/wildfire/registration.py:112,222` |
| valid mask | warped support > 0.999, eroded with a 3x3 kernel | | `xoftr/wildfire/registration.py:241` |
| XoFTR resolutions | coarse 1/8, fine 1/2; fine window 5; medium window 3 | model definition | `xoftr/vendor/xoftr/src/config/default.py:9-11` |

## XoFTR fine-tuning

| Parameter | Value | Description | Defined in |
|---|---|---|---|
| `xoftr_finetune.epochs` | 8 (`--quick`: 1) | | `xoftr/config.json:74`, `xoftr/wildfire/xoftr_finetune.py:29` |
| `batch_size` | 4 | | `xoftr/config.json:75`, `xoftr/wildfire/xoftr_finetune.py:29` |
| `learning_rate` / `weight_decay` | 2e-5 / 0.1 (AdamW) | | `xoftr/config.json:76`, `xoftr/wildfire/xoftr_finetune.py:29` |
| `freeze_backbone_epochs` | 2 | backbone frozen for these epochs | `xoftr/config.json:77`, `xoftr/wildfire/xoftr_finetune.py:283` |
| input size | 360 x 640 (H x W) | | `xoftr/wildfire/xoftr_finetune.py:30` |
| `warp_jitter` | 0.08 | random perspective corner jitter (fraction of width/height) | `xoftr/wildfire/xoftr_finetune.py:30,92` |
| `failure_penalty_px` | 50.0 | validation score for an image whose fit fails | `xoftr/wildfire/xoftr_finetune.py:31` |
| `gradient_clip` / `amp` | 1.0 / false | | `xoftr/wildfire/xoftr_finetune.py:31` |
| loss | 0.5 x coarse focal + 0.3 x fine focal + 0.04 x sub-pixel | focal alpha 0.25, gamma 2.0; sub-pixel term over matches within squared distance 25 | `xoftr/wildfire/xoftr_finetune.py:190,214,217` |
| RGB augmentation | probability 0.4: fog/smoke/dark/blur, severity U(0.1, 0.5) | | `xoftr/wildfire/xoftr_finetune.py:97-98` |
| thermal augmentation | probability 0.5: gain U(0.7,1.3), offset U(-20,20), noise sigma U(0,6) | | `xoftr/wildfire/xoftr_finetune.py:101-103` |
| BatchNorm | kept in eval mode | preserves pretrained statistics | `xoftr/wildfire/xoftr_finetune.py:281` |

## Inference and evaluation

| Parameter | Value | Description | Defined in |
|---|---|---|---|
| tiling | 512 x 512 tiles, stride 384, softmax averaged in overlaps | | `xoftr/wildfire/inference.py:10-42` |
| resize to original grid | bilinear, then renormalise and argmax | | `xoftr/wildfire/evaluate.py:99-101` |
| `evaluation.alarm_probability` | 0.5 | default pixel threshold when not calibrated | `xoftr/config.json:61` |
| `evaluation.alarm_min_pixels` | 16 | minimum connected-component size (8-connectivity) | `xoftr/config.json:62`, `xoftr/wildfire/evaluate.py:26` |
| threshold calibration | maximum pixel F1 on validation precision-recall curve | Active and Smoldering | `xoftr/wildfire/evaluate.py:199-200` |
| PR curve | 1000-bin histogram approximation | | `xoftr/wildfire/metrics.py:49` |
| `evaluation.save_overlays` / `save_probabilities` | true / false | | `xoftr/config.json:59-60` |
| thermal anomaly module | disabled (window 31, z 3.0, contrast 8.0, min region 3) | unverified colour palette | `xoftr/config.json:64-71` |

## Ablation search space (not a hyperparameter search)

| Item | Values | Defined in |
|---|---|---|
| fusion models | rgb, thermal, early, cmx, cmx_gated | `xoftr/wildfire/study.py:21` |
| encoders | mit_b0, mit_b2 | `xoftr/wildfire/common.py:64` |
| baseline | model rgb, backbone mit_b0 | `xoftr/wildfire/study.py:22` |
| alignment variants (step 12) | xoftr, xoftr_fallback, xoftr_pooled (pretrained); xoftr_fallback, xoftr_pooled (fine-tuned); xoftr_fallback + CLAHE | `xoftr/wildfire/study.py:35-42` |
| alignment variants (step 4) | xoftr, xoftr_pooled, xoftr+CLAHE, xoftr fine-tuned, xoftr_pooled fine-tuned | `xoftr/wildfire/study.py:28-34` |
| pre-processing (step 13) | `data.thermal_repr = gray_clahe` | `xoftr/wildfire/study.py:44` |
| regularisation (step 14) | `thermal_dropout = 0.0`; `rgb_corruption_probability = 0.0` | `xoftr/wildfire/study.py:45` |
| robustness | fog 0.2/0.4/0.6, smoke 0.3/0.6/0.9, dark 0.3/0.6, blur 0.4/0.8, thermal_off | `xoftr/wildfire/study.py:23-24` |
