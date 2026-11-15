# HotSight Pipeline Plan (v1.0)

> Supersedes the dataset, label and evaluation choices in `01_pipeline_design.md`.
> Scope: **still RGB–thermal image pairs**. Real-time video is future work.
> No code yet. This is the design.

**Tags**
- **[K]** Known method; check its current version or paper before citing.
- **[D]** Our own design decision.
- **[HS]** Taken from the HotSight dataset card.

---

## 0. Final pipeline at a glance

```
HotSight Data/ (951 hand-labelled pairs) + PseudoDataset10s (2,214, train clips only)
 │
 ├─① Data cleaning ── recovered IR, palette fixes, timing-gap flags, split files
 │
 ├─② Pre-processing
 │     thermal: palette → scalar, denoise, CLAHE, (super-resolution)
 │     RGB:     CLAHE-L (ablation), dehaze channel (ablation), tiling
 │     GAN/diffusion: RGB→thermal translation, thermal SR, smoke/fire synthesis (training only)
 │
 ├─③ Registration: fine-tuned XoFTR, per frame → MAGSAC++ homography
 │     quality gate → fallback to HotSight's own homography
 │     outputs: warped thermal + thermal-valid mask + alignment confidence
 │
 ├─④ Fusion + segmentation
 │     two encoders (RGB, thermal) → reliability-gated fusion → decoder
 │     5 classes: Active, Smouldering, Warm, Background, Unknown
 │
 ├─⑤ Post-processing: RGB-thermal consistency rules, small-region filter, boxes from masks
 │
 └─⑥ Evaluation: both held-out-site splits, per-class IoU, alignment error,
                 synthetic smoke curve, missing modality
```

---

## 1. Dataset: HotSight

| Item | Detail **[HS]** |
|---|---|
| Content | 951 hand-labelled RGB–thermal frame pairs from 2 prescribed burns: Canopy (496 pairs) and Graminoid (455 pairs) |
| RGB | 2688×1512, DJI Mavic 2 Enterprise Dual |
| Thermal | FLIR Lepton, 160×120 detector **upscaled on board to 640×360**, colourised, non-radiometric, 8.7 fps |
| Labels | Every RGB pixel: 1 Active, 2 Smouldering, 3 Warm, 4 Background, 5 Unknown. Unknown is a real class the model must predict |
| Alignment | IR→RGB homography for each frame range (122 ranges) plus the clicked control points (`points.json`). Control-point error: median 2.03 px, max 15.13 px |
| Splits | `splits_graminoid.csv` (Graminoid is the test site) and `splits_canopy.csv` (Canopy is the test site). Validation = whole flight blocks |
| Extra data | `PseudoDataset10s`: 2,214 frames with automatic labels (YOLO + IR threshold + SAM) |
| Licence | **Not yet published** (paper under review). Check before publishing or redistributing |

**Use:** report **both** held-out-site splits for every experiment. Use pseudo-labelled frames **only** from clips that are in the training split.

---

## 2. Pre-processing

### 2.1 Data cleaning (always on)
1. Where `ir/fXXXXX_recovered.png` exists, use it instead of the original (87 frames with RGB blended into the thermal).
2. Canopy-16 uses a different thermal palette: give it its own palette conversion, or exclude it and report that.
3. Flag pairs whose RGB–thermal time gap is over 0.1 s (`nearest_gap_s`; there are 13). Keep them for training, but report results with and without them.
4. Graminoid-11 and -14 have copied homographies with no control points, so leave them out of the alignment evaluation.

### 2.2 Thermal processing (in order)

| Step | Options | Default |
|---|---|---|
| a. Palette → scalar | Invert the colour map with a lookup table (nearest colour on the palette curve) to get one intensity channel | **On.** Never feed palette colours directly |
| b. Denoise | Bilateral filter, non-local means, BM3D **[K]** | Bilateral (the Lepton is noisy) |
| c. Contrast | **CLAHE** (Contrast-Limited Adaptive Histogram Equalisation) with a small clip limit and 8×8 tiles; gamma; global or per-clip normalisation | CLAHE as a **separate extra channel**; keep the plain scalar as well |
| d. Super-resolution | Bicubic (baseline); GAN SR (Real-ESRGAN **[K]**); **RGB-guided thermal SR** (guided filter, or a learned guided-SR network) | Bicubic. GAN SR and guided SR are ablations (see the §2.4 caution) |
| e. Extra channels | Gradient magnitude, local contrast | Optional ablation |
| f. Warp | Warp into the RGB frame with the §3 homography, plus a **thermal-valid mask** (the thermal camera covers only part of the RGB frame) | **On** |

Thermal input tensor = [scalar, CLAHE scalar, valid mask].

### 2.3 RGB processing

| Step | Options | Default |
|---|---|---|
| a. Resolution | 2688×1512 is too large to train at full size. Options: downsample to 1344×756; **random 1024×1024 crops** at full resolution; tiled inference with overlap | Crops for training, sliding-window inference |
| b. Contrast | **CLAHE on the L channel (LAB colour space)**, so colours aren't distorted | Ablation only. It can exaggerate smoke texture |
| c. Dehazing | Dark Channel Prior; learned dehazers (e.g. AOD-Net, DehazeFormer **[K]**) | **Never replace the RGB input** (it would erase evidence of smouldering and unknown). At most add a dehazed copy as an extra input, as an ablation |
| d. Normalisation | ImageNet mean and standard deviation (matches the pretrained weights) | On |

### 2.4 GAN and diffusion methods (training-time only)

| Use | Method **[K]** | Purpose | Risk and rule |
|---|---|---|---|
| **G1 RGB → pseudo-thermal** | CycleGAN, pix2pix, IC-GAN (built for RGB→IR on wildfire imagery) | (i) Pseudo-thermal pairs for XoFTR fine-tuning, which is XoFTR's own training idea; (ii) extra training pairs from RGB-only fire images | Hallucinated heat. **Never use it at test time**, and never as a label source |
| **G2 Thermal super-resolution** | Real-ESRGAN, SRGAN, RGB-guided SR | Recover detail lost in the 160×120 → 640×360 upscale | Can invent hotspots. Use it only if it improves Active and Smouldering IoU on validation; report an ablation |
| **G3 Smoke synthesis** | Physical scattering model (I = J·t + A·(1−t)) with fractal-noise density (baseline); GAN or diffusion smoke | Robustness augmentation and graded smoke tests | **Use different generators for training and testing** |
| **G4 Fire-scene synthesis** | Mask-guided diffusion (e.g. FLAME Diffuser, which generates fire images from masks) | More rare **Active** examples (under 4% of pixels) | Domain gap; keep the share of synthetic data small and ablate it |
| **G5 Missing-thermal imputation** | Same as G1 | Fill RGB regions outside the thermal footprint | Ablation only; the valid mask plus modality dropout is the default |

**Rule:** generated data goes into training only. All test sets stay real, except the clearly labelled synthetic-smoke stress test.

### 2.5 Augmentation (training)
- **Joint geometric:** flip, scale 0.5–2×, crop, small rotation, applied identically to RGB, thermal, mask and valid mask.
- **Misalignment jitter:** shift or warp the thermal by 0–8 px, so the model tolerates registration error.
- **RGB photometric:** brightness, contrast, hue, blur, glare, low light.
- **Synthetic smoke (G3, generator A):** apply with probability 0.3.
- **Thermal:** noise, gain and offset changes, mild saturation.
- **Modality dropout:** blank RGB 10% of the time, thermal 15% of the time.
- **Class balancing:** oversample crops that contain Active pixels; optionally copy-paste Active regions.

---

## 3. Registration: fine-tuning XoFTR for this domain

### 3.1 Baseline
1. Run **pretrained XoFTR** on every held-out-site pair. Inputs: grey RGB downscaled to about the thermal scale (≈ 640 px wide), and the thermal scalar after CLAHE.
2. Compute a homography with **MAGSAC++**.
3. Score it against the clicked control points: RMSE in px at full RGB resolution, and the % of pairs under 5 px and under 10 px.
4. Compare with **HotSight's own per-range homography**. This is the bar to beat.

### 3.2 Fine-tuning plan (pretrained weights → wildfire domain)

| Step | What |
|---|---|
| Training data | Training-split pairs only, plus the training-clip pseudo frames (more pairs; labels aren't needed for matching) |
| Ground-truth correspondences | (a) **Synthetic homography supervision** (exact): take a pair, warp the thermal with a random known homography, and combine it with the provided alignment. (b) Correspondences from the provided homographies, down-weighted because they are noisy (2–15 px) |
| Pseudo-thermal | G1-generated pseudo-thermal images from RGB as additional pairs (XoFTR-style pseudo-thermal augmentation) |
| Domain augmentation | Synthetic smoke on RGB, low-gain thermal look, Lepton noise, blur |
| Losses | Keep XoFTR's own coarse-matching and fine-refinement losses, unchanged |
| Schedule | 1. Freeze the backbone and train the matching layers (about 5 epochs, lr ≈ 1e-4). 2. Unfreeze everything at lr ≈ 1e-5 with cosine decay. Select the checkpoint by **validation control-point RMSE** |
| Leakage control | The test-site clips are never seen. Run both splits, so you end up with one fine-tuned XoFTR per split |

### 3.3 Use in the pipeline
- **Per-frame homography** from the fine-tuned XoFTR, with a **quality gate**: inliers ≥ N and reprojection error ≤ k px. If the gate fails, fall back to HotSight's per-range homography.
- **Outputs:** warped thermal, thermal-valid mask, and an alignment-confidence map (inlier density) that goes to the fusion gate.

### 3.4 Research question
Does per-frame XoFTR alignment beat HotSight's per-range homography, first in alignment error, then in **Active and Smouldering IoU**? HotSight's own notes say timing gaps, drift and parallax add error that one homography per range can't remove.

---

## 4. Fusion models

| Level | Models | Role |
|---|---|---|
| None (single modality) | RGB-only, thermal-only | Lower bounds |
| Early: input stacking | Stack RGB + thermal scalar + valid mask into a 5-channel input for one encoder | Simplest fusion baseline |
| Early: image fusion | CDDFuse, SeAFusion, SwinFusion, TDFusion (task-driven) **[K]**: they produce a fused image for a single-stream segmenter | Tests whether fusing images first is enough |
| **Mid: feature fusion (main)** | **CMX** (gated cross-modal rectification + fusion modules), **CMNeXt**, **Sigma** (Mamba; 61.3 mIoU on MFNet, verified), CRM_RGBTSeg, RSGMamba (reliability-gated) **[K]** | Main family |
| Late | Separate RGB and thermal segmenters; average their probabilities, or weight them by learned confidence | Graceful-degradation baseline |
| **Proposed** | CMX-style two-stream network + **per-pixel reliability gate** + residual deformable alignment | Our contribution |

**The reliability gate takes four inputs:**
1. RGB visibility / smoke-likelihood features
2. Thermal saturation
3. The **thermal-valid mask**
4. The XoFTR alignment confidence

**What it does:** it weights how much each modality contributes at every pixel. Outside the thermal footprint it falls back to RGB-only automatically.

**Residual deformable alignment:** a small offset network at stride 8 and 16 corrects the misalignment left after the homography. It is trained with an auxiliary loss on XoFTR's matches.

---

## 5. Segmentation models

| Model | Why |
|---|---|
| **SegFormer (MiT-B2 → B4)** | Default. CMX is built on it, so single-modality and RGB-thermal results are directly comparable |
| UPerNet + Swin-T/B or ConvNeXt | Strong CNN/transformer reference |
| **Mask2Former (Swin-B)** | Accuracy ceiling |
| DeepLabV3+ / U-Net | Classic baselines that reviewers expect |
| Foundation backbones: **DINOv2** (and newer versions **[K]**) with a linear or UPerNet head; **SAM 2 with an RGB-thermal adapter** (SHIFNet-style) | Few-label regime (951 pairs); strong features that transfer to new sites |

**Loss:** weighted cross-entropy (class weights from `annotation_label_by_*.csv`) + **Dice** + focal (γ = 2). Unknown is trained as a normal class.

---

## 6. Fine-tuning the transformers for this domain

| Step | Setting |
|---|---|
| Initialisation | RGB encoder: ImageNet or ADE20K-pretrained SegFormer / Swin / DINOv2. **Thermal encoder: a copy of the RGB weights**; adapt the first layer to 3 thermal channels by averaging the pretrained filters |
| Stage 0 (optional) | RGB-thermal warm-up on MFNet / PST900 so the fusion modules start from sensible values |
| Stage 1 | **Pseudo-label pre-training:** train on `PseudoDataset10s` (training clips) + hand-labelled training data, with a lower loss weight on pseudo-labels |
| Stage 2 | **Fine-tune on the hand labels only** |
| Optimiser | AdamW, lr 6e-5 for the encoders, **10× higher for the fusion modules and decoder**, weight decay 0.01, layer-wise lr decay 0.9 for ViT backbones |
| Schedule | 1.5k iterations of linear warm-up, then poly decay. Freeze the encoders for the first ~2k iterations, then unfreeze |
| Small-data options | **Parameter-efficient fine-tuning** (LoRA or adapters on the foundation backbones); EMA weights; strong augmentation (§2.5) |
| Batch and crops | 1024² crops, batch 4–8, mixed precision, oversampling of crops containing Active |
| Model selection | Validation mIoU on whole flight blocks; **the test site is never used for tuning** |
| Repeats | 3 seeds per configuration; report mean ± standard deviation (the dataset is small) |

---

## 7. Post-processing
- **Remove tiny regions** below a minimum area for each class.
- **RGB-thermal consistency:**
  - Active predicted where thermal is low inside the valid footprint → down-weight it (likely glare or a reflection).
  - High thermal with Background predicted → flag it as a possible hidden Smouldering or Warm area.
- **Boxes from connected components** of the Active and Smouldering masks, for hotspot localisation.

---

## 8. Evaluation

| Group | Metrics |
|---|---|
| Segmentation | mIoU over 5 classes, **IoU for each class (Active and Smouldering are key)**, F1/Dice, boundary F-score |
| Hotspot localisation | Hit rate and F1 for each Active/Smouldering region (centroid inside the ground-truth region), mean distance in pixels |
| Generalisation | **Both** held-out-site splits; the gap between validation and test site |
| Alignment | Control-point RMSE; % of pairs under 5 / 10 px; pretrained vs fine-tuned XoFTR vs provided homography |
| Robustness | Synthetic smoke curve (generator B, 5 levels); RGB missing / thermal missing / noisy inputs; results **inside vs outside the thermal footprint** |
| Pseudo-labels | Gain from adding `PseudoDataset10s` |
| Size | Parameters and GFLOPs, reported only |

### Experiment matrix (run on both splits)
1. Single modality: RGB / thermal × SegFormer-B2
2. Pre-processing ablations: thermal CLAHE, denoise, SR (bicubic / GAN / guided); RGB CLAHE; dehazed channel
3. Alignment: provided / pretrained XoFTR / fine-tuned XoFTR / + residual deformable alignment
4. Fusion: 5-channel early / image fusion (CDDFuse, TDFusion) / CMX / Sigma / late / **proposed**
5. Gate components on or off: valid mask, alignment confidence, modality dropout
6. Data: with or without pseudo-labels; with or without G1/G4 synthetic data
7. Backbone: SegFormer-B2/B4, Swin + UPerNet, Mask2Former, DINOv2 + LoRA

---

## 9. Order of work
1. Download `Data/`, check alignment with `viewer.html`, build the data loader and cleaning (§2.1).
2. Baselines: RGB-only and thermal-only SegFormer on both splits.
3. Measure pretrained XoFTR against the control points, then fine-tune it (§3).
4. Early fusion, CMX, Sigma.
5. The proposed gated model, plus pseudo-label training.
6. Pre-processing and GAN ablations.
7. Robustness tests and the write-up.
