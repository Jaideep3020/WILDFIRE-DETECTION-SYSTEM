# XoFTR-Aligned RGB–Thermal Fusion for Wildfire Segmentation Under Smoke

Preliminary results and a failure analysis on the HotSight dataset

CSD361 – Introduction to Machine Learning

Bavineni Navneet (2410110529) · Korrapati Jaideep (2410110565) · Punuru Shyam (2410110592) · Molleti Satya Sai Harshil (2410110878)

---

# Problem: find the fire when smoke hides it

- Wildfires spread fast; crews need to know **where material is actively burning**, not just where smoke is
- Drones carry an **RGB camera** (fine detail) and a **thermal camera** (sees heat)
- Smoke scatters visible light and **hides the flames exactly when they matter most**
- Long-wave infrared (8–14 µm) passes through smoke, so thermal still shows hot material
- **Our question:** does thermal, aligned to RGB with XoFTR, raise Active-fire recall on an unseen burn site under heavy smoke?

---

# Problem definition (ML view)

| | |
|---|---|
| **Input** | A drone RGB frame (2688×1512) and its thermal frame (640×360, colour palette) |
| **Output** | A class for every RGB pixel: Active fire, Smoldering, Warm, Background, Unknown |
| **Learning objective** | Learn visual and thermal patterns of burning material that hold on a new site and under smoke |
| **ML category** | Supervised learning · multi-class **semantic segmentation** (pixel-wise classification) · deep learning for computer vision |
| **Focus metric** | **Active-fire recall** (a missed fire is the costly error), always reported with precision |

---

# Why it matters

- **Societal:** faster, safer firefighting; early warning when fire hides under smoke
- **Industrial:** drone monitoring of prescribed burns, forestry and utility corridors
- **Scientific:** tests whether learned cross-modal matching (XoFTR) works as the alignment step of a fusion segmenter
- **Use cases:**
  - Prescribed-burn monitoring: map the flame front and hot spots in real time
  - Wildfire response: locate active fire under a smoke plume for crew safety
  - Post-fire mapping: find smoldering and warm areas that can re-ignite

---

# Why it is hard (ML challenges)

- **Class imbalance:** Active fire is only 1–4% of pixels
- **Distribution shift:** train on a forest site, test on a grassland site flown twice as high
- **Two sensors, two geometries:** RGB and thermal differ in resolution, field of view and timing, so they must be aligned
- **Missing modality:** 22–32% of fire pixels lie outside the thermal camera's view
- **Non-radiometric thermal:** colour palette with automatic gain, not temperature
- **Little labelled smoke data:** smoke must be synthesised
- **Small validation set:** 69 frames, so selection is noisy (overfitting to validation is a risk)

---

# Related work

| Paper | Method | Dataset | Limitation for our problem |
|---|---|---|---|
| Tuzcuoğlu et al., XoFTR, CVPRW 2024 | Detector-free coarse-to-fine transformer matcher for visible–thermal images | METU-VisTIR (visible–thermal pairs) | Gives matches, not an alignment; never tested on low-texture fire thermal |
| Xie et al., SegFormer, NeurIPS 2021 | Mix Transformer encoder + light MLP decoder | ADE20K, Cityscapes, COCO-Stuff | RGB only; fails when smoke hides the scene |
| Zhang et al., CMX, IEEE T-ITS 2023 | Two-stream RGB-X segmentation with feature rectification and fusion | MFNet RGB-T, NYU Depth V2, others | Assumes pre-aligned images; fuses everywhere, even where thermal is missing |
| Ha et al., MFNet, IROS 2017 | Early RGB-thermal segmentation network | MFNet urban RGB-T (own) | Urban driving, radiometric-style thermal, no smoke |
| Huang et al., ICML 2022; Peng et al., CVPR 2022 | Modality competition; gradient modulation | Theory; audio-visual (CREMA-D, Kinetics-Sounds) | Show joint training under-uses the weaker modality: thermal here |
| Hoyer et al., DAFormer, CVPR 2022 | Training tricks for cross-domain segmentation | GTA→Cityscapes, Synthia→Cityscapes | Needs unlabelled target images; not applied to fire |

**Gap:** no study evaluates learned cross-modal matching as the alignment step of a wildfire fusion segmenter, on an unseen site, under smoke, with non-radiometric thermal. HotSight has no published baseline, so ours are, to our knowledge, the first cross-site results.

---

# Dataset: HotSight (the only dataset used)

- **951 paired drone frames** from two prescribed burns; hand-drawn per-pixel labels
- RGB 2688×1512 · thermal 640×360 colour palette (upscaled from a 160×120 FLIR Lepton, non-radiometric) · manual RGB–thermal homography per frame range
- **5 classes (target):** Active (flames), Smoldering (smoke, no flames), Warm (burned, hot), Background, Unknown (hidden)
- **Official graminoid-out split:**

| Split | Site | Frames | Active pixels |
|---|---|---|---|
| Train | Canopy (forest, 30–35 m) | 427 | 1.80% |
| Validation | Canopy | 69 | 1.15% |
| Test (never seen) | Graminoid (grassland, 61 m) | 455 | 3.74% |

---

# Proposed ML pipeline

1. **Raw data:** HotSight RGB, thermal, labels
2. **Preprocessing:** strict label decoding, resize to 1344×756, ImageNet normalisation, RGB CLAHE
3. **Alignment:** XoFTR matches → MAGSAC++ homography → quality gate → pooled per frame range, manual fallback
4. **EDA + augmentation:** imbalance and site shift; synthetic smoke (70% of crops), darkness, scale, flips
5. **Model training:** MiT-B0 SegFormer (RGB) or two-stream CMX with a smoke-gated thermal branch
6. **Optimisation:** checkpoint by validation Active recall (precision ≥ 0.3); recall-oriented alarm threshold
7. **Evaluation:** recall, precision, F1/Dice, IoU, mIoU, AP, frame recall; smoke and thermal stress tests
8. **Prediction:** 5-class mask and fire regions on the unseen site

---

# Stage 1: XoFTR RGB–thermal alignment

- Both images in grayscale at 640×360 → **XoFTR** (pretrained, 640 checkpoint): coarse matching at 1/8, refined in a fine window
- **MAGSAC++** fits a thermal-to-RGB homography (6 px threshold)
- **Quality gate:** ≥ 12 matches, ≥ 10 inliers, inlier ratio ≥ 0.25, coverage ≥ 2%, median error ≤ 6 px, plausible warp
- **Pooled:** cameras are rigidly mounted, so one homography per frame range, fitted to all its frames
- **Fallback:** if rejected, use the dataset's manual homography (recorded)
- Output: warped thermal + a **valid mask** (where thermal exists); frames > 0.1 s apart get no thermal

---

# Stage 2: segmentation models

| Model | Input and fusion | Why it is compared |
|---|---|---|
| RGB only (A1) | RGB, one MiT-B0 encoder | What RGB alone achieves on a new site |
| Early fusion (A1) | RGB + thermal + valid mask stacked (7 channels) | Does naive fusion help? |
| RGB smoke-trained (A2) | RGB + CLAHE, smoke/dark/scale training | Fair baseline: same data as the proposed model |
| **Proposed (A2)** | Two encoders, CMX fusion, per-pixel **smoke-gated** thermal | Our method |

- Smoke-opacity head: reads RGB features + dark-channel haze cue, predicts opacity ô
- Thermal gate per stage: **g = t · σ(f(F_rgb, F_ir, ô, t))**, t = valid mask × alignment reliability
- Output **F = F_rgb + g · (FFM − F_rgb)**: falls back to pure RGB where g = 0

---

# Training: synthetic smoke and loss

- Real labelled smoke is rare → **synthesise it**: I′ = (1 − o)·I + o·A (opacity o, smoke colour A)
- **Training:** 3 generators (plumes, veil, billows), 70% of crops, severity 0.2–0.9
- **Test:** a different fractal generator, never seen in training, levels 0.4 / 0.6 / 0.8 / 1.0
- Dense smoke (o > 0.6) outside the thermal view → label ignored (no sensor can see it)
- **Loss:** L = CE(y, ŷ) + λ [ BCE(o, ô) + 1 − Dice ] (λ = 1 for the proposed model)
- MiT-B0 (ImageNet) · AdamW lr 6e-5, wd 0.01, cosine · 15 epochs · batch 4 · 512×512 crops · mixed precision · seed 42

---

# Experimental setup

- **Hardware:** laptop with NVIDIA RTX 4060 (8 GB); a 15-epoch run takes about 1–1.5 h
- **Software:** Python 3.11, PyTorch 2, timm, OpenCV, NumPy, matplotlib; XoFTR and CMX code (vendored); 67 automated tests
- **Protocol:** train on Canopy, choose on Canopy validation, test once on Graminoid
- Every choice (checkpoint, threshold, logit adjustment) uses **validation only**
- **Inference:** 512×512 tiles, stride 384, averaged softmax, upsampled to 2688×1512
- **Metrics:** recall, precision, F1 (= Dice), IoU, mIoU, AP, frame recall, region recall

---

# Result 1: XoFTR alignment works where it is accepted

| Method | Aligned by XoFTR | Fallback | Agreement with manual |
|---|---|---|---|
| Per frame | 51 (5%) | – | 1.72 px |
| Per frame, CLAHE input | 46 (5%) | – | 1.69 px |
| **Pooled per range** | **147 (15%)** | 802 | **1.37 px** |

- The manual fit itself has a 2.03 px median landmark error, so accepted XoFTR fits are as accurate
- **Robust to smoke:** 84–86% of aligned frames stay aligned under heavy synthetic smoke
- **Limitation:** low-texture, saturated thermal fails the gate; 440 of 455 test frames use the fallback

---

# Result 2: segmentation (Active fire)

| Metric | RGB (A1) | Early fusion (A1) | RGB smoke-trained (A2) | Proposed (A2) |
|---|---|---|---|---|
| Val recall (clean) | **0.784** | 0.744 | 0.732 | 0.677 |
| Val recall (heavy smoke) | – | – | **0.623** | 0.498 |
| Test recall (clean) | 0.384 | **0.402** | 0.336 | 0.353 |
| Test precision (clean) | 0.654 | 0.630 | 0.729 | **0.737** |
| Test F1 / Dice | 0.484 | **0.491** | 0.460 | 0.478 |
| Test mIoU | 0.251 | **0.280** | 0.191 | 0.262 |
| Test frame recall | 0.950 | 0.934 | 0.998 | **1.000** |
| Test recall (heavy smoke) | **0.271** | 0.228 | 0.266 | 0.211 |
| Test precision (heavy smoke) | 0.705 | 0.768 | 0.743 | **0.831** |

- Good on the same site (0.68–0.78), about half on the new site (0.34–0.40), less under heavy smoke (0.21–0.27)
- **The proposed fusion does not beat the smoke-trained RGB model** on recall; it gives higher precision and mIoU

---

# Result 3: robustness under smoke

| Condition | RGB smoke-trained | Proposed fusion |
|---|---|---|
| Clean | 0.336 / 0.729 | 0.353 / 0.737 |
| Smoke 0.6 | 0.328 / 0.720 | 0.295 / 0.809 |
| Smoke 0.8 (heavy) | 0.266 / 0.743 | 0.211 / 0.831 |
| Smoke 0.8 at dusk | 0.222 / 0.731 | 0.205 / 0.831 |
| Thermal removed | – | 0.374 / 0.685 |
| Thermal shifted 20 px | – | 0.344 / 0.734 |

(recall / precision on the unseen test site)

- Smoke training flattens the RGB curve
- Removing thermal **raises** fusion recall → thermal adds precision, not recall

---

# Why is recall low? Error analysis

1. **No implementation error:** audit of decoding, resizing, normalisation, tiling, metrics and calibration, backed by unit tests
2. **Site and label shift (main cause):** missed fire is predicted **Warm** or Background; Warm is 1.4% of validation pixels but 33.9% of test pixels
3. **One clip dominates:** Graminoid-10 holds 36% of test fire pixels at recall 0.12; it labels wide bands of fire, ash and grass
4. **Ranking failure:** Active AP falls from 0.69–0.72 (validation) to 0.49–0.51 (test)
5. **Decoding hides recall:** a validation-chosen threshold raises test recall 0.34 → 0.52 (RGB) and 0.35 → 0.56 (fusion)
6. **Thermal contributes little:** the gate ignores the smoke map; thermal alone ≈ chance (AP 0.039 vs 0.040)
7. **Not causes:** small fires, image resolution, test-time scale

---

# After the report: progress toward higher recall

- **Recall recipe (A3, RGB):** class-weighted CE + **focal-Tversky** on Active, scale augmentation 0.4–1.4, 30 epochs, weight EMA

| Active recall | Before (A2 RGB) | After (A3) |
|---|---|---|
| Validation, clean | 0.732 | **0.778** |
| Validation, heavy smoke | 0.623 | **0.663** |
| Test, clean (argmax) | 0.336 | **0.401** |
| Test, at alarm threshold | 0.521 | **0.542** |

- **Thermal check:** converting the colour palette to a single heat channel gives thermal alone test AP 0.121 (vs 0.039), so fusion work continues
- **Phase 2 fusion (A4):** modality dropout, a thermal auxiliary loss, no thermal leakage outside its view, and a gate that can use the smoke map. Implemented and tested; training is next

---

# Conclusion

- Built a full **RGB–thermal wildfire segmentation pipeline** on HotSight: XoFTR alignment with a quality gate and fallback, RGB, early-fusion and smoke-gated CMX models, and a leakage-free cross-site, recall-focused evaluation
- **XoFTR:** 15% of frames aligned on its own, 1.4 px from the manual fit, robust to smoke
- **Segmentation is preliminary:** unseen-site Active recall 0.34–0.40 (0.21–0.27 under heavy smoke); the proposed fusion does **not** yet beat a smoke-trained RGB model
- **We found why:** site and label shift, argmax decoding, a gate that ignored the smoke map, and non-radiometric thermal; no code error
- **Since then:** a recall recipe raises recall (validation +0.046, test +0.065), and the thermal input has been fixed

---

# Future work

- **Model:** train the Phase 2 fusion; larger encoder (MiT-B2); recall loss; per-region decision rules
- **Data:** HotSight's pseudo-labelled frames; fire copy-paste; a validation set that contains Warm; real smoky frames
- **Alignment:** fine-tune XoFTR on HotSight; validate a looser quality gate to raise its 15% acceptance
- **Evaluation:** several seeds; both held-out directions; component-level recall
- **Deployment:** an on-board model for the drone, real-time tiles, alerts to fire crews

---

# Thank you

Questions?

Code: github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM · Dataset: huggingface.co/datasets/hotsightdataset/HotSight
