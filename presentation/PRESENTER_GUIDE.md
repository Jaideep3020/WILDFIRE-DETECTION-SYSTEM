# Presentation guide (CSD361, Gamma)

Files in this folder:
- `GAMMA_PASTE.md`: the deck text, one card per `---`. Paste it into Gamma.
- `images/`: every figure, numbered by the slide it belongs to.
- This guide: how to build the deck in Gamma, which image goes on which slide, what to say, who presents, and likely questions.

All numbers come from the submitted report (`Final_Report_CSD361`) and the result files in the repository. The "After the
report" slide (17) shows work done after submission: A3 recall recipe and thermal check. Keep it clearly labelled as
such, or drop it if the presentation must match the report exactly.

## 1. Build the deck in Gamma

1. gamma.app → **Create new** → **Paste in text**.
2. Paste the whole of `GAMMA_PASTE.md`.
3. Choose **"Preserve this exact text"**, not "Generate" or "Condense". Otherwise Gamma rewrites the numbers.
4. Card splitting: **"Card-by-card" (by `---`)**. You should get 20 cards.
5. Theme: a clean, light, academic theme. Avoid busy backgrounds; the charts have white backgrounds.
6. Image source: **"No images"** or "Only my images". Do not use AI or stock images on result slides.
7. Generate, then add the images from `images/` card by card (table in section 2). Use **Insert → Image → Upload**,
   then pick a layout: image right, or image full-width below the text.
8. Tables: check that Gamma kept every table as a table. If one became bullets, re-insert it with Insert → Table.
9. Export: **Share → Export → PDF and PPTX**. Keep the PDF as a backup in case the projector laptop has no internet.

## 2. Slide-by-slide: image and speaker notes

Timing assumes about 15 minutes, 20 slides, four speakers (about 4 minutes each). The speaker split is a suggestion.

| # | Card | Image(s) to add | Speaker |
|---|---|---|---|
| 1 | Title | none, or `images/02_dataset_sample.png` cropped as background | Jaideep |
| 2 | Problem: find the fire when smoke hides it | `images/03_smoke_levels.png` (full width) | Jaideep |
| 3 | Problem definition (ML view) | none | Jaideep |
| 4 | Why it matters | none, or a small part of `02_dataset_sample.png` | Jaideep |
| 5 | Why it is hard | `images/07_class_distribution.png` | Jaideep |
| 6 | Related work | none (the table fills the slide) | Navneet |
| 7 | Dataset: HotSight | `images/02_dataset_sample.png` | Navneet |
| 8 | Proposed ML pipeline | `images/04_ml_pipeline.png` (right side), optionally `images/05_study_roadmap.png` | Navneet |
| 9 | Stage 1: XoFTR alignment | `images/06_workflow_two_stage.png` and `images/08a_xoftr_accepted_through_smoke.jpg` | Navneet |
| 10 | Stage 2: segmentation models | `images/06_workflow_two_stage.png` (if not used on 9) | Shyam |
| 11 | Training: synthetic smoke and loss | `images/03_smoke_levels.png` | Shyam |
| 12 | Experimental setup | none | Shyam |
| 13 | Result 1: XoFTR alignment | `images/08b_xoftr_accepted_test_site.jpg`, `images/08c_xoftr_rejected.jpg` | Shyam |
| 14 | Result 2: segmentation | `images/09_recall_overview.png`, and on an extra card `images/10_segmentation_examples.png` | Harshil |
| 15 | Result 3: robustness under smoke | `images/11_recall_vs_smoke.png` | Harshil |
| 16 | Why is recall low? | `images/12a_confusion_matrices.png`, `images/12c_recall_per_clip.png`, `images/12d_decoding_rules.png` (split over two cards if crowded) | Harshil |
| 17 | After the report | `images/13_a3_recall_recipe.png`, `images/14_thermal_check.png` | Jaideep |
| 18 | Conclusion | `images/05_study_roadmap.png` | Jaideep |
| 19 | Future work | none | Jaideep |
| 20 | Thank you / questions | none | all |

Spare figures for questions (put in a hidden appendix card): `12b_pr_curves.png` (AP 0.70 → 0.50, ranking
failure) and `12e_training_curves.png` (co-adaptation: lower training loss, flat validation recall).

### Speaker notes

**1. Title.** "We study detecting active wildfire from drones when smoke hides the flames, by adding a thermal camera
aligned with XoFTR. These are preliminary results with a careful analysis of why they are not yet good enough."

**2. Problem.** Point at the smoke strip: "At level 0.8 more than half the scene is hidden. RGB loses the flames; thermal
can still see heat. That is the motivation for fusion."

**3. Problem definition.** Input: an RGB and a thermal frame. Output: one of five classes for every pixel. This is supervised
semantic segmentation: classification at every pixel. We optimise for recall of Active fire, because a missed fire is
worse than a false alarm. We always show precision too, so recall cannot be inflated by painting everything as fire.

**4. Why it matters.** Three real uses: prescribed-burn monitoring, wildfire response under smoke, and post-fire
hot-spot mapping. The scientific angle: nobody has tested XoFTR as the alignment step of a fire segmenter.

**5. Why it is hard.** Use the class-distribution chart: Active fire is a few percent of pixels. Warm is 1.4% of
validation but 34% of test, so the test site looks different. 22–32% of fire is outside the thermal view. The thermal is
a colour palette, not a temperature.

**6. Related work.** XoFTR is our base paper for alignment; SegFormer and CMX are the segmentation models; MFNet is
early RGB-thermal work. The modality-competition papers explain why a fusion model can ignore the weaker sensor. That
is exactly what we later found. The gap: no one evaluated learned matching for fire fusion on an unseen site under
smoke. HotSight has no published baseline yet.

**7. Dataset.** 951 frames from two burns. We train on the forest (Canopy) and test on the grassland (Graminoid),
which was flown twice as high. It is a cross-site test, the hardest honest protocol. HotSight is the only dataset we use;
the smoke is generated in code.

**8. Pipeline.** Walk down the eight boxes. Stress two design choices. Alignment has a quality gate and a recorded fallback,
because a wrong warp is worse than none. Every decision uses validation only, never the test site.

**9. Stage 1: XoFTR.** XoFTR finds matching points between RGB and thermal; MAGSAC++ turns them into a homography; the gate
rejects bad fits. Pooling: the cameras are rigidly mounted, so one homography per frame range. The example matches through
visible smoke.

**10. Stage 2: models.** Four models form a ladder of fair comparisons. Each pair differs by one factor. The proposed model
has two encoders and a gate that should open thermal where the smoke head says RGB is hidden. Where the gate is 0, it is
exactly the RGB model.

**11. Training.** The smoke formula is the standard scattering blend. The training smoke and the test smoke come from
different generators, so the test measures generalisation, not memorising one smoke style.

**12. Setup.** One laptop GPU; about 1–1.5 hours per run, which limited how many experiments we could run. 67 automated
tests check the pipeline.

**13. Result 1.** Pooled XoFTR aligns 15% of frames by itself, within 1.4 px of the manual fit, and keeps working
under smoke. The rejected example shows why most frames fail: saturated, low-texture thermal gives too few consistent
matches.

**14. Result 2.** The key bar chart: about 0.75 recall on the same site, about 0.35–0.40 on the new site, lower under
smoke. Be direct: the proposed fusion does not beat the smoke-trained RGB model on recall (0.498 vs 0.623 on validation
smoke). It does have the highest precision. The segmentation examples show fires are found but drawn too thin.

**15. Result 3.** Smoke training makes RGB robust. Removing thermal raises the fusion model's recall, so thermal is
adding precision, not recall.

**16. Why recall is low.** This is the main contribution of the analysis. No code bug. Missed fire becomes Warm or
Background: a site and label shift. One clip, with very wide fire labels, holds a third of the fire. Choosing the
threshold on validation lifts recall from 0.34 to 0.52 with no retraining. The gate test shows the gate never learned to
use the smoke map.

**17. After the report.** Acting on that diagnosis: a recall-oriented loss, wider scale augmentation and longer training
raise recall on every split (validation +0.046, test +0.065). Converting the thermal palette to a heat channel triples
the thermal evidence. The improved fusion is coded and tested; training is next.

**18. Conclusion.** We have a complete, tested pipeline; XoFTR alignment works where accepted; the fusion objective is not
met yet; we know why; and the first fix already helps.

**19. Future work.** Train Phase 2 fusion, more and better data, better XoFTR acceptance, more seeds, then deployment.

## 3. Mapping to the course template

| Template section | Slides |
|---|---|
| 1. Introduction / Motivation (definition, relevance, ML challenges, use cases) | 2–5 |
| 2. Related Work (papers, methods, datasets, limitations, comparison table) | 6 |
| 3. Proposed Approach: data acquisition, preprocessing, EDA/features, model, optimisation, evaluation, pipeline diagram | 7–11 |
| 4. Final Results: setup, quantitative, comparison, visualisations, interpretation, error analysis | 12–17 |
| 5. Conclusion | 18 |
| 6. Future Work | 19 |
| 7. ML vs CV vs DL (where it fits) | slide 3: "supervised semantic segmentation, deep learning for computer vision"; features are learned by transformers, not hand-engineered |

## 4. Likely questions and short answers

- **Why recall and not accuracy?** Background is over 40–90% of pixels; a model that predicts no fire scores high
  accuracy. Missing a fire is the costly error, so recall of Active is the focus, always shown with precision.
- **Why does fusion not help?** Three findings: the gate ignored the smoke map, as forcing it changes nothing; the
  colour-palette thermal carries almost no standalone fire evidence; and the RGB stream inside the fusion model co-adapted
  and became less smoke-robust.
- **Is the test set leaked into choices?** No. Checkpoints, thresholds and logit adjustment are chosen on validation only;
  the test site is read only for reporting.
- **Why is XoFTR's acceptance so low?** The thermal is an upscaled 160×120 palette image, often saturated around fire, with
  little texture to match. Accepted fits are as accurate as the manual one; the gate keeps bad warps out.
- **Is the synthetic smoke realistic?** It is a stress test, not proof for real smoke. The test generator differs from the
  training ones, so the model cannot memorise it. Checking on real smoky frames is future work.
- **How reliable are differences?** Single seed; differences below about 0.04 may be noise. A3's gains (+0.046 clean, +0.040
  smoke on validation) are just above that and consistent across splits.
- **What is the best model now?** The A3 recall recipe (RGB): test recall 0.401 at argmax, 0.542 at the alarm threshold.
