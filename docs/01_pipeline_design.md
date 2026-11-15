# Robust RGB–Thermal Wildfire Detection & Segmentation — Pipeline Design (v0.1)

> Status: initial research and design only. No code yet.
> Date: 2026-11-15

## How much to trust each statement

| Tag | Meaning |
|---|---|
| **[V]** | **Verified.** Survived a 3-vote adversarial fact check against the primary source. |
| **[S]** | **From search results.** Comes from search results or secondary pages with the source linked, but not fully read and checked. arxiv.org could not be reached during this research session, so most papers were seen only through search snippets. **Check these before quoting them in a paper.** |
| **[K]** | **Background knowledge.** Not re-checked in this session. |
| **[D]** | **Design decision or hypothesis.** Ours, not a published result. |

---

## 1. Goal

Build a **robust, multimodal (visible RGB + thermal LWIR) system** that **segments flame and smoke** and **raises fire alarms** from UAV or tower imagery. It must keep working when visibility is poor:

- dense smoke that hides flames in RGB
- night and low light
- partial occlusion by canopy or terrain
- small, distant ignitions
- confusers: sun glare, reflections, sun-heated rocks and roofs, vehicles, streetlights

**Core idea.** Thermal shows *where it is hot* and largely sees through smoke, but its boundaries are blurry and it can't see smoke itself. RGB shows *what it looks like*: texture, smoke plumes, flame colour. RGB fails in smoke and at night. **A fusion model should learn, at every pixel, which modality to trust.**
[S: thermal is the reliable hotspot signal with noisy boundaries, while RGB gives structure but degrades in smoke — arXiv 2512.12199. Thermal guides RGB for flames hidden by smoke — FlameFinder, arXiv 2404.06653]

### Scope: still images first, real time later

| | **Phase A — this project (current scope)** | **Phase B — future work** |
|---|---|---|
| Input | **Still RGB–thermal image pairs**, one pair at a time | Video streams from a UAV or tower |
| Registration | XoFTR run **on every pair**, offline; accuracy over speed | Calibrate once per flight or session and reuse, with drift monitoring |
| Model | Accuracy-first fusion model; no latency budget | Distilled real-time student on Jetson / TensorRT |
| Temporal cues | None; each pair is judged on its own | Tracking, flicker and plume motion, N-of-M frame alarms |
| Main metrics | mIoU, IoU per class, F1, robustness by smoke level | All of these plus FPS, latency, power, time-to-detect |

Everything below is written for **Phase A**. Items that only matter in Phase B are marked **[Future]**. **[D]**

### Outputs (Phase A)

1. **Pixel masks:** `flame`, `smoke`, `background`. Optional extras: `hotspot/smouldering`, `burnt`.
2. **Boxes** for fire and smoke instances.
3. **An image-level fire / no-fire decision** with a confidence and a measure of how reliable each modality was.

---

## 2. Pipeline at a glance

```
┌────────────────────────┐   ┌───────────────────────────┐   ┌────────────────────────────────┐
│ S1 Acquisition &       │   │ S2 Cross-modal REGISTRATION│   │ S3 FUSION + SEGMENTATION        │
│ Calibration            │──▶│ (XoFTR-centred, per pair)  │──▶│ Two-stream encoder (RGB, T)     │
│ • RGB + radiometric    │   │ • XoFTR matches → MAGSAC   │   │ • residual deformable alignment │
│   LWIR, HW time-sync   │   │ • rig-prior fallback       │   │ • reliability-gated fusion      │
│ • lens undistortion    │   │ • optional dense warp      │   │   (CMX-style rectification /    │
│ • heated checkerboard  │   │ • alignment-confidence map │   │   Mamba / RSG gating)           │
└────────────────────────┘   └───────────────────────────┘   │ • modality dropout in training  │
                                                              └──────────────┬─────────────────┘
                                                                             │ shared fused features
                              ┌───────────────────────────────┬──────────────┴───────────────┐
                              ▼                               ▼                              ▼
                   ┌────────────────────┐        ┌──────────────────────┐       ┌───────────────────────┐
                   │ S4a Seg head       │        │ S4b Detection head   │       │ S4c Aux heads          │
                   │ flame/smoke masks  │        │ RT-DETR / YOLO-style │       │ per-modality logits,   │
                   │ (SegFormer/M2F)    │        │ boxes for alerting   │       │ reliability maps       │
                   └─────────┬──────────┘        └──────────┬───────────┘       └───────────┬───────────┘
                             └────────────────┬─────────────┘                               │
                                              ▼                                             │
                         ┌───────────────────────────────────────────────────┐              │
                         │ S5 Post-processing                                 │◀────────────┘
                         │ • RGB-T consistency rules (glare / hot-rock reject)│
                         │ • cascade verifier on candidate detections         │
                         │ • [Future] temporal tracking + mask smoothing      │
                         │ • [Future] geo-referencing (UAV pose)              │
                         └───────────────────────────────────────────────────┘
   OFFLINE ONLY: S0 data engine. XoFTR alignment → radiometric pseudo-labels → SAM 2 refinement → human QA
```

---

## 3. Stage-by-stage design

### S0 — Data engine (offline, the most important stage)

**The main problem:** no large, pixel-labelled, well-aligned RGB–thermal flame + smoke segmentation dataset exists (see §4). So the first deliverable is a dataset pipeline, not a model. **[D]**

1. **Align** the raw pairs (FLAME 2, FLAME 3, FireMan, own flights) with the S2 registration.
2. **Make flame pseudo-labels** from radiometric temperature: a threshold on the radiometric TIFFs. One FLAME 3 study used **80 °C** to build fire masks because FLAME 3 has no manual masks. **[S: arXiv 2609.01390]**
3. **Carry labels across modalities.** The XoFTR warp moves thermal-derived masks into the RGB frame, and RGB-drawn smoke masks into the thermal frame. This is a key use of XoFTR beyond fusion. **[D]**
4. **Refine with SAM 2.** Prompt it with boxes plus several points taken from the pseudo-labels. On fire data, box + multi-point prompting worked best, giving mIoU 0.64 and Dice 0.75 on the Khan dataset. **[S: ProFSAM, arXiv 2510.21782]**
5. **Human QA** on a stratified subset. Over-sample dense smoke, night and small fires.
6. **Build a "fire behind smoke" test split.** Take FLAME 2 frames labelled *Smoke* where the fire is visible only in IR. FLAME 2's Fire label means "visible in RGB **or** IR", and its Smoke label means "≥50% of the RGB frame is smoke". **[S: FLAME 2 data page]**
7. **Mine hard negatives:** sun-heated rock, roofs, vehicles, glare, sunsets, fog and cloud (§3-S5).

### S1 — Acquisition & calibration

- **Sensors.** Co-mounted RGB plus *radiometric* LWIR, with hardware or timestamp synchronisation. Store radiometric TIFFs, not colourised JPGs. Colourised thermal JPGs pass through automatic gain control and a palette, so the temperature values are lost. That kills thresholding and physically meaningful normalisation. FLAME 3's main contribution is adding radiometric TIFFs. **[S: arXiv 2412.02831]**
- **Calibration.** Calibrate each camera's intrinsics and distortion with a heated or cross-modal checkerboard, then a stereo extrinsic between the two.
  FLAME 3 reports leftover RGB–thermal misalignment from lens distortion that hurts pixel-level tasks. A secondary summary puts it at roughly 20 px. **[S]**
  So undistortion must happen **before** registration.
- **Parallax rule of thumb [K/D].**
  - A single homography is only correct for a planar or distant scene.
  - At typical UAV mapping altitudes it is usually adequate.
  - At low altitude, or with tall trees and steep terrain near the camera, a residual dense or deformable correction is needed (S2-step 4 and S3).

### S2 — Registration with XoFTR (and how XoFTR helps segmentation)

**What XoFTR is [S: arXiv 2404.09692; K for details]:**
- A detector-free, LoFTR-style coarse-to-fine transformer matcher for **visible ↔ thermal** images.
- **Masked-image-modelling pre-training** on paired visible–thermal images, so it learns features that hold across the two modalities.
- **Fine-tuning with pseudo-thermal augmentation** generated from visible images.
- **Fine-level refinement for sub-pixel matches.**
- Introduces the **METU-VisTIR** benchmark: six urban scenes, cloudy and sunny, thermal from a DJI Mavic 3 Thermal. It reports relative-pose AUC@20 of about **55.1** (cloudy–cloudy) and **45.0** (cloudy–sunny), well above LoFTR and DKM.
- The dataset licence is CC BY-NC-SA; check the code licence before any commercial use.

**How XoFTR is used. Six roles, roughly in order of value [D]:**

| # | Role | Where | Why it helps segmentation and detection |
|---|---|---|---|
| R1 | **Dataset alignment.** XoFTR matches → MAGSAC++ homography (or dense warp) → warp thermal into the RGB frame | Offline (S0) | Pixel-level fusion and mask supervision need pixel-aligned pairs. FLAME 2 is only coarsely cropped to a similar field of view. **[S]** |
| R2 | **Label transfer between modalities** | Offline (S0) | Thermal pseudo-labels (temperature) become RGB-frame masks and vice versa, which roughly doubles the useful labels |
| R3 | **Per-pair registration with a quality gate.** Run XoFTR on every pair; accept the homography only if the inlier count and reprojection error pass a threshold | Per image pair | With still images there is no speed limit, so per-pair matching (even dense warps) is affordable and handles small mount shifts between captures |
| R4 | **Rig-prior fallback.** For pairs that fail the gate, often dense-smoke pairs, use a robust homography aggregated from the clear pairs taken with the same camera setup | Per image pair | Dense smoke removes RGB texture, so matching *will* fail exactly when fire is present. The fallback keeps those hard pairs usable instead of dropping them |
| R5 | **Alignment-confidence map** (inlier density, reprojection error) as an extra input to fusion | Per image pair | Lets the fusion gate trust thermal less where alignment is uncertain, for example at tree-top edges with parallax |
| R6 | **Supervision for a learned deformable-alignment module** inside the fusion network. XoFTR correspondences act as sparse targets or as initialisation | Training | A hybrid of explicit and implicit alignment: XoFTR gives the global warp, and the network learns the residual. This follows the BusReF pattern: coarse affine, then fine deformable, then fusion. **[S: arXiv 2401.00285]** |

**Matchers to benchmark against XoFTR for R1/R3:**
- **MINIMA (CVPR 2025).** A modality-invariant data engine that can retrain LoFTR, RoMa and LightGlue. It claims to beat modality-specific matchers *including XoFTR* across 19 cross-modal cases. **[S]**
- **MatchAnything (2025).** RoMa (dense, accurate) and ELoFTR (semi-dense, fast) variants pre-trained across modalities. **[S: arXiv 2501.07556]**
- **LightGlue.** Most accurate of 12 matchers in a UAV RGB-thermal homography study. **[S: preprints 202509.0307]**
- **M-RIFT.** Used to align the RGBT-3M fire dataset. **[S: Remote Sens. 17(15):2593]**
- **Cross-spectral point features (2025).** Over 75% of homographies had corner error below 10 px on MultiPoint; sparse and suited to edge devices. **[S: arXiv 2505.12593]**

**Registration-free alternatives (the ablation contrast to an explicit XoFTR stage):**
- **Fire SOD for unregistered RGB-IR (Fire 2025, 8, 415).** A Deformable Alignment Module inside the network; tested on an outdoor RGB-T wildfire set. **[S]**
- **GSCNet + URTF (2026).** Unaligned UAV RGB-T segmentation with deformable offsets in a modality-invariant subspace and an illumination-aware choice of anchor modality. URTF has 25,519 unaligned pairs. **[S: arXiv 2604.26893]**
- **CF-Deformable DETR (IJCAI 2024).** Alignment-free detection for weakly aligned visible-IR pairs. **[S]**
- **B-SR (2025).** Self-supervised bidirectional deformation fields with no registration ground truth. **[S: arXiv 2505.06920]**
- **TPS-driven alignment-free RGB-T SOD (AAAI 2026).** **[S: arXiv 2512.21856]**

**[Future]** For real-time video, replace per-pair matching with one robust homography per flight or altitude band, plus a low-rate drift monitor.

**Design decision [D]:** use the **hybrid**. A per-pair XoFTR homography (or the rig-prior fallback) gives the global alignment, and a learned deformable module in the fusion network corrects the residual. Prove it with the §5 ablation: none vs. homography vs. dense vs. learned-only vs. hybrid.

### S3 — Fusion

Three fusion levels, each kept as a baseline or a part of the system:

| Level | What fuses | Candidates | Pros | Cons |
|---|---|---|---|---|
| **Early / pixel** | A fused image goes into a single-stream segmenter | Task-driven fusion: **TDFusion (CVPR 2025)**, SeAFusion, TarDAL, CDDFuse; prompt/text-controllable fusion: **CtrlFuse**, Text-IF **[S]** | Reuses RGB-pretrained segmenters; easy to interpret | Fixed fusion before the task. Simple early fusion **underperformed** in the FLAME 3 comparison **[S: 2609.01390]** |
| **Mid / feature (main)** | Two encoders that exchange and gate features at each stage | **CMX** (CM-FRM rectification + FFM cross-attention) **[S: arXiv 2203.04838]**; **Sigma** (Siamese Mamba) **[V]**; **RSGMamba** (reliability-aware self-gated Mamba, 2026) **[S]**; CMNeXt, DFormer, CRM_RGBTSeg **[K]** | Learns which modality to trust per pixel; best-performing family. Transformer feature-level fusion looked most promising on FLAME 3 **[S]** | About twice the encoder cost; assumes rough alignment |
| **Late / decision** | Separate RGB and thermal heads, combined by confidence weighting | FLAME 3 cross-attention late fusion: 97.73% F1, but for *classification* **[S]** | Degrades gracefully when one sensor fails; cheap | Misses cross-modal cues at the feature level |

**Verified facts about Sigma [V]:**
- **mIoU:** 60.2 / 61.1 / 61.3 on MFNet (VMamba-T/S/B) and 88.6 / 87.8 on PST900 (T/S).
- **Size:** about 70–121M parameters and 139–241 GFLOPs for VMamba-S/B. There are **no published Jetson latency figures**, and Mamba scan kernels are hard to run under TensorRT.
- **No fire data:** it has never been trained on fire or smoke. CRM_RGBTSeg (about 61.4 on MFNet) is comparable or better.

**Proposed main model, "thermal-anchored reliability-gated fusion" [D]:**
1. **Two encoders.** RGB uses a SegFormer-MiT or VMamba backbone; thermal uses a lighter copy. The thermal input is *radiometric*: clipped temperature plus local-contrast channels, not a colour palette.
2. **Residual deformable alignment** at stride 8 and 16, initialised from the S2 warp and supervised by XoFTR matches (R6).
3. **Reliability estimator per pixel and per stage**, from:
   - RGB visibility (dark channel / contrast / smoke-likelihood)
   - thermal saturation
   - the S2 alignment confidence (R5)

   Its output is a gate over a **CMX-style channel+spatial rectification** or a **RSGMamba-style gate**. Treat this as the "CMX gated" idea made explicit, and keep plain CMX as a baseline.
4. **Modality dropout and corruption during training:**
   - blank or blur RGB with synthetic smoke and haze
   - drop thermal
   - saturate thermal

   This follows robust RGB-T work such as **RTFDNet (2026)** and **VPFNet** **[S]**. Evaluate with the missing / random-missing / noisy protocol from **arXiv 2503.18445** **[S]**.
5. **Auxiliary per-modality heads** (deep supervision). Their disagreement also becomes an alarm-confidence feature.

### S4 — Heads

- **S4a Segmentation.** Use a light all-MLP decoder (SegFormer-style) as the edge baseline and **Mask2Former** as the accuracy reference. **[K]**
  - Classes: `flame`, `smoke`, `background`, plus an optional `hotspot` taken from the radiometric threshold.
  - Smoke is semi-transparent and its boundary is fuzzy. Consider a **soft / density target** for smoke (regress opacity) alongside the hard mask. **[D]**
- **S4b Detection.** An RT-DETR- or YOLO11-style head on the fused features, used for alerting and tracking.
  - **CF-Deformable DETR** shows that a DETR-style head can tolerate leftover misalignment. **[S]**
  - **RGBT-3M** provides a dual-backbone RGB-T fire/smoke detector and bounding-box labels for this head. **[S]**
- **S4c Foundation-model route.**
  - Use **SAM 2** offline for labelling (S0).
  - Benchmark **SHIFNet**, which adapts SAM 2 to RGB-T with language guidance. Reported mIoU is 89.8 on PST900 and 59.2 on MFNet; the mapping of these numbers to the paper is unverified. **[S: arXiv 2503.02581]**
  - SHIFNet is a few-label option, not an on-board model.
- **[Future] Edge model.** Distil the main model into a real-time student. **RoboFireFuseNet** (PIDNet-S + SwinV2-T, RGB-T flame + smoke segmentation, with annotations on FLAME 2) is the closest published template. **[S]**

### S5 — Post-processing, temporal reasoning, false-positive suppression

- **RGB-T consistency rules [D]:**
  - **Hot and static, but no smoke and no flame-like texture over many frames** → likely sun-heated rock or roof. Down-weight it.
  - **Bright or flame-coloured in RGB but cold in thermal** → glare, reflection, sunset or lights. Reject it.
  - **Smoke in RGB with no thermal anomaly** → keep as a *smoke-only early warning*. The fire may be hidden or still smouldering.
- **Cascade verifier.** Pass candidate alarms to a second-stage classifier. A YOLO11 + EfficientNetV2-B0 cascade was used against IR glare, headlights and streetlights. **[S: arXiv 2512.23594]**
- **Hard negatives.** Hard-negative training is used by a real-time RGB-T UAV fire detector on Jetson Orin NX. **[S: Remote Sens. 18(12):1869]**
- **[Future] Temporal reasoning.** Track boxes (ByteTrack-style) and smooth masks with an exponential moving average. Flame flicker and plume motion are cues; an alarm needs N of M frames. **[D]**
- **[Future] Geo-referencing.** Use the UAV pose and a DEM to project masks to a fire-perimeter map. This is optional and comes after the research phase.

---

## 4. Datasets

| Dataset | Modalities | Size | Labels | Alignment | Use |
|---|---|---|---|---|---|
| **FLAME 2** (IEEE DataPort 10.21227/krde-h753) | RGB + IR (JPG, not radiometric) | 53,451 frame pairs, 254×254 | **Frame-level** Fire/NoFire, Smoke/NoSmoke | Only cropped to a similar field of view | Weakly supervised pretraining; "fire behind smoke" split; R1 alignment target **[S]** |
| **FLAME2-DT** (10.21227/zzx3-pt71) | RGB + T | 1,280 pairs, 640×512 | Fire + smoke annotations (page says pixel-level, but lists box counts; **check**) | Registered by feature matching | First supervised RGB-T fire+smoke set **[S]** |
| **FLAME 3** (arXiv 2412.02831) | RGB + **radiometric TIFF** + colourised thermal JPG | Kaggle subset of 622 Fire / 116 No-Fire quartets; full 6-burn set on request | Classification; secondary sources mention about 2k masks | About 20 px residual misalignment reported | **Primary** training and evaluation set; temperature pseudo-labels **[S]** |
| **RGBT-3M** (Remote Sens. 17(15):2593) | RGB + TIR, time-synced, multi-scene | ? | **Boxes:** smoke, fire, person | M-RIFT registered | Detection head; cross-domain test **[S]** |
| **FireMan-UAV-RGBT** (Zenodo 13732947) | RGB + T video, boreal Finland | 20 paired videos | Classification | ? | Cross-domain (boreal) and temporal tests **[S]** |
| **Corsican Fire DB** | Visible + IR (mostly **NIR**, not LWIR) | About 640 pairs | Segmentation masks | Aligned | Small ground-level segmentation test; *not* a true RGB-thermal benchmark **[S]** |
| **HotSight** | Paired RGB–thermal UAV | ? | Combustion-state segmentation + hotspot localisation (from the title) | ? | **Watch.** Only the title was found; get the paper **[S]** |
| **URTF** (with GSCNet) | Unaligned UAV RGB-T | 25,519 pairs, 61 classes | Segmentation | **Unaligned on purpose** | Pretrain the alignment module **[S]** |
| MFNet, PST900 | RGB-T | — | Segmentation | Aligned | Generic RGB-T pretraining; sanity-check reproductions **[V/K]** |
| RGB-only fire/smoke sets (D-Fire, FASDD, SMOKE5K, …) | RGB | — | Boxes / masks | — | Pretrain the RGB branch and the smoke class **[K]** |

**Gap [D]:** there is no large, pixel-labelled, radiometric, well-aligned RGB-T *flame + smoke* set with dense-smoke and night coverage. Building one with S0 is a publishable contribution in its own right.

---

## 5. Evaluation protocol

**Accuracy**
- mIoU and per-class IoU (flame, smoke)
- Dice / F1 and boundary F-score; small-fire recall split by object size
- Detection mAP@50 and mAP@50:95
- Image level: fire / no-fire recall at a fixed false-positive rate, and false-positive rate on the confuser set
- [Future] Video level: false alarms per flight-hour and time-to-detect

**Robustness (the headline results)**
- **Stratify every metric by condition:** clear / light smoke / dense smoke, day / night, small fires, confuser scenes.
- **Sensor-failure protocol (arXiv 2503.18445):** RGB missing, thermal missing, random missing, noisy, and synthetic smoke of increasing density on RGB. Report the *drop* from clean conditions.

**Registration**
- Corner or reprojection error against manually clicked control points on FLAME 3 / own data
- Inlier ratio and matching success rate as smoke density rises

**Efficiency (report, don't optimise yet)**
- Parameters and GFLOPs for every model, so the Phase B choice is informed
- [Future] FPS / latency / power on Jetson Orin (NX/AGX) under TensorRT

**Key ablations [D]**
1. Registration: none / rig prior / XoFTR homography / dense (RoMa-MatchAnything) / learned-only / **hybrid**
2. XoFTR vs. MINIMA vs. LightGlue vs. MatchAnything for R1 and R3
3. Fusion level: early (TDFusion) / mid (CMX, Sigma, RSGMamba) / late / **proposed gated**
4. With vs. without the reliability gate, the alignment-confidence input, and modality dropout
5. Thermal input: radiometric vs. colourised JPG

**Hypotheses [D]**
- **H1:** Explicit XoFTR-initialised alignment beats implicit-only alignment on *boundary* IoU and small-fire recall.
- **H2:** Reliability gating raises flame IoU most in the dense-smoke stratum.
- **H3:** Radiometric thermal input beats a colourised palette by a clear margin.
- **H4:** The hybrid alignment has the smallest drop in the sensor-failure protocol.

---

## 6. Risks & open problems

1. **XoFTR fails in smoke.** RGB texture disappears exactly when the fire is present → per-pair quality gate plus the rig-prior fallback (R3/R4); report how many pairs needed the fallback.
2. **XoFTR's domain.** METU-VisTIR is urban, not wildland vegetation → fine-tune on fire-domain pairs. Speed is not a concern for still images; Jetson runtime matters only in Phase B.
3. **Biased labels.** An 80 °C threshold misses smouldering fire and partly-hidden flames, and picks up hot surfaces → SAM 2 refinement + human QA + a separate `hotspot` class.
4. **Thermal saturation and automatic gain control** near large fires; colourised JPG thermal is not physical → insist on radiometric data.
5. **Parallax** at low altitude, where a homography is not enough → residual deformable module.
6. **[Future] Edge deployment.** Two Mamba/transformer encoders are heavy → distil to a PIDNet-class student in Phase B.
7. **Domain shift** across prescribed burns (Arizona: FLAME), boreal forest (Finland: FireMan), seasons and sensors → cross-dataset tests and domain randomisation.
8. **Evidence gap in this research round.** Only the Sigma facts are **[V]**. Re-verify every **[S]** item, especially numbers, before writing them up. This needs arxiv.org allowed in the environment's network settings.

---

## 7. Phased roadmap

| Phase | Goal | Exit criterion |
|---|---|---|
| **P0 Literature & data** | Get FLAME 2, FLAME2-DT, FLAME 3 (full set), RGBT-3M, FireMan, HotSight; re-verify the **[S]** claims | Data inventory and a verified literature table |
| **P1 Registration study** | Benchmark XoFTR, MINIMA, LightGlue, MatchAnything and M-RIFT on fire pairs with clicked ground truth; choose the R1/R3 method | Aligned dataset v1; per-pair alignment-confidence maps |
| **P2 Data engine** | Pseudo-labels → SAM 2 → QA; condition-stratified splits including "fire behind smoke" | Pixel-labelled RGB-T flame+smoke set v1 |
| **P3 Baselines** | RGB-only, thermal-only, early (TDFusion), mid (CMX, Sigma), late | Reproducible baseline table |
| **P4 Proposed model** | Reliability-gated, alignment-aware fusion with modality dropout | Beats the best baseline in the dense-smoke stratum (H2) |
| **P5 Robustness & false positives** | Consistency rules, cascade verifier, sensor-failure tests | False-positive target met on the confuser set |
| **P6 Still-image evaluation & write-up** | Cross-dataset tests, full ablations | Phase A paper / report |

**Phase B — future work (real time)**

| Phase | Goal | Exit criterion |
|---|---|---|
| **F1 Video & temporal** | Per-flight registration with drift monitor; tracking and N-of-M frame alarms | Lower false alarms per hour than single-image decisions |
| **F2 Edge** | Distil to a real-time student; TensorRT on Jetson Orin | Target FPS (e.g. ≥15) at an acceptable IoU drop |
| **F3 Field validation** | Own flights or controlled burns | End-to-end report |

---

## 8. Sources

**Registration**
- XoFTR — https://arxiv.org/abs/2404.09692 · https://github.com/OnderT/XoFTR
- MINIMA — https://openaccess.thecvf.com/content/CVPR2025/html/Ren_MINIMA_Modality_Invariant_Image_Matching_CVPR_2025_paper.html
- MatchAnything — https://arxiv.org/abs/2501.07556
- UAV RGB-T homography / 12 matchers — https://www.preprints.org/manuscript/202509.0307/v1
- Cross-spectral point features — https://arxiv.org/html/2505.12593v1
- Fire SOD on unregistered RGB-IR — https://www.mdpi.com/2571-6255/8/11/415
- GSCNet / URTF — https://arxiv.org/html/2604.26893v1
- CF-Deformable DETR — https://ijcai.org/proceedings/2024/84
- B-SR — https://arxiv.org/pdf/2505.06920v1.pdf
- BusReF — https://arxiv.org/pdf/2401.00285
- TPS alignment-free RGB-T SOD — https://arxiv.org/html/2512.21856v1

**Fusion and segmentation**
- CMX — https://arxiv.org/abs/2203.04838 · https://github.com/huaaaliu/RGBX_Semantic_Segmentation
- Sigma **[V]** — https://arxiv.org/abs/2404.04256 · https://github.com/zifuwan/Sigma
- RSGMamba — https://www.alphaxiv.org/abs/2604.12319
- VPFNet — https://arxiv.org/abs/2307.08536
- RTFDNet — https://arxiv.org/pdf/2603.09149
- Sensor-failure benchmark — https://arxiv.org/pdf/2503.18445v3.pdf
- SHIFNet — https://arxiv.org/abs/2503.02581
- TDFusion — https://liner.com/review/taskdriven-image-fusion-with-learnable-fusion-loss (cite the CVPR 2025 paper)
- CtrlFuse — https://www.alphaxiv.org/abs/2601.08619
- Frequency-Guided Fusion — https://www.themoonlight.io/en/review/frequency-guided-fusion-for-rgb-thermal-semantic-segmentation

**Wildfire-specific**
- FLAME 3 — https://arxiv.org/abs/2412.02831
- RGB-IR fusion comparison on FLAME 3 — https://arxiv.org/abs/2609.01390
- FLAME 2 — https://open.clemson.edu/all_data/3173
- FLAME2-DT — https://ieee-dataport.org/documents/flame2-dt
- RGBT-3M — https://www.mdpi.com/2072-4292/17/15/2593
- FireMan-UAV-RGBT — https://zenodo.org/records/13732947
- FlameFinder — https://arxiv.org/abs/2404.06653
- RoboFireFuseNet — https://gitfront.io/r/dfotiou/eiTd3o9UURjn/RoboFireFuseNet-private
- ProFSAM — https://arxiv.org/abs/2510.21782
- Micro-UAV thermal-RGB perimeter tracking — https://arxiv.org/pdf/2512.12199
- Jetson Orin NX RGB-T fire detection — https://www.mdpi.com/2072-4292/18/12/1869
- RGB-NIR false-positive cascade — https://arxiv.org/abs/2512.23594
- NASA AMS IR real-time detection — https://arxiv.org/pdf/2601.14475
- HotSight (title only) — https://alpbardic.github.io/
