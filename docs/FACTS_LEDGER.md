# Facts ledger (a snapshot; may be out of date)

Notes with `path:line` sources that the README was written from, taken at commit eff8b1d. The code has changed since; use it as a map, and verify against the code before relying on a line number.

Generated 2026-11-16 from the repository at commit eff8b1d. Sources: file reads, grep with line numbers, `--help` of every script,
`pytest --collect-only`, an import-only parameter count, and two web searches (SegFormer, MAGSAC++ arXiv IDs).
Not run: training, dataset download, package installation, the full tests (they were run earlier in the session: 19 passed, 1 skipped).

## 1. One-line description
Step-by-step research pipeline: XoFTR RGB-thermal alignment + CMX-style fusion + SegFormer (MiT) segmentation on the HotSight dataset.

## 2. Problem, inputs, outputs
- Problem: pixel segmentation of fire states from paired RGB/thermal drone frames; test whether aligned thermal + fusion helps on an unseen burn site.
  (docs/archive/02_hotsight_pipeline.md; xoftr/wildfire/study.py module docstring)
- Input: HotSight `Data/` (RGB PNG, thermal PNG, ASCII masks, homography.json, samples.csv, splits_*.csv) - xoftr/wildfire/dataset.py:51-141
- Output: per-image 5-class masks (labels.png IDs 1..5), overlays, region JSON, metrics JSON/CSV, tables - xoftr/wildfire/evaluate.py:55-180

## 3. Pipeline stages (script -> input -> output)
| # | Script | Input | Output |
|---|---|---|---|
| 0 | steps/00_make_config.py | config.json, CLI | local_config.json |
| 1 | steps/01_data.py | dataset folder | cache manifest/audit, <results>/manifests/ |
| 2 | steps/02_match_pairs.py | manifest, weights_xoftr_640.ckpt | match_cache/, matching_pairs/, preprocessed/ |
| 3 | steps/03_finetune_xoftr.py | manifest, checkpoint | xoftr_finetune_<split>/ |
| 4 | steps/04_registration_study.py | manifest, checkpoints | registration_summary.csv |
| 5-7 | steps/05_train.py, 06_evaluate.py, 07_robustness.py | any config | run folder, metrics, robustness |
| 10-14 | steps/10_baseline.py ... 14_ablation_regularization.py | ablation_state.json | run folders, ablation_summary.csv |
| 15-17 | steps/15_final_runs.py, 16_final_robustness.py, 17_report.py | ablation_state.json | predictions, tables, FINAL_RESULTS.md |
Also: status.py (progress viewer), run_all.py (optional runner), run.py (legacy single-run), bootstrap.py (install + MiT weights).
All 20 scripts: `--help` returned success (validated 2026-11-16).

## 4. File inventory
See README.md section 3 (annotated tree). 97 tracked files; 12 commits (2026-11-15..16); remote origin https://github.com/Jaideep3020/WILDFIRE-DETECTION-SYSTEM.
Vendored: xoftr/vendor/xoftr (Apache-2.0), xoftr/vendor/cmx (MIT, (c) 2022 Huayao Liu) - xoftr/THIRD_PARTY.md.

## 5. Datasets
- HotSight (hotsightdataset/HotSight on Hugging Face). Facts about its content (951 pairs, 2 burns, 496 Canopy / 455 Graminoid, RGB 2688x1512,
  thermal 640x360 upscaled from 160x120, 5 classes, homography per frame range, 87 blended-IR frames recovered, card says licence pending)
  come from the dataset card text supplied by the user; they are NOT stored in the repo except via docs/archive/02_hotsight_pipeline.md and checks in code.
- Split counts verified in code: graminoid-out 427/69/455, canopy-out 406/49/496 - xoftr/wildfire/dataset.py:144-145.
- Classes/colours: xoftr/wildfire/__init__.py (CLASSES, COLORS).

## 6. Models (verified by import, no download)
- Encoder/decoder: MiT-B0 / MiT-B2 + SegFormer MLP decoder - xoftr/wildfire/model.py:13,25; xoftr/vendor/cmx/encoders/dual_segformer.py:473-494; xoftr/vendor/cmx/decoders/MLPDecoder.py:22-83
- Instantiated parameter counts (computed here, pretrained=False): B0 rgb/thermal/cmx/cmx_gated 11,192,013; B0 early 11,203,021;
  B2 rgb/thermal/cmx/cmx_gated 65,511,821; B2 early 65,533,837. rgb/thermal/cmx/cmx_gated all instantiate both branches (unused branch counted).
- Pretrained: nvidia/mit-b0, nvidia/mit-b2 (xoftr/wildfire/weights.py:53-55); XoFTR weights_xoftr_640.ckpt (config.json:17, user-supplied, not in repo).
- CONFLICT FIXED: an earlier README said the CMX fusion module used 8 attention heads. Code: heads follow the encoder per stage, [1,2,5,8]
  for both MiT-B0 and MiT-B2 (xoftr/vendor/cmx/encoders/dual_segformer.py:328-331, 476, 492).

## 7. Hyperparameters
Full list with path:line: docs/HYPERPARAMETERS.md. Values are "default in code/config"; none are from reported results (no results exist).

## 8. Results found in repo artifacts
None. No metrics, logs, runs, checkpoints or figures exist in the repository. -> README Results table is an empty TODO.

## 9. Commands
Validated: `--help` of all scripts; `python -m pytest --collect-only -q` -> 20 tests collected. Earlier in this session: `pytest -q` -> 19 passed, 1 skipped (CPU, synthetic data).
Not run: any step on real data/GPU/Drive; bootstrap.py install/download; CI workflow (never executed on GitHub).

## 10. Environment
- Python: tested on 3.13 (environment used here); CI workflow uses 3.11 (.github/workflows/tests.yml) - unverified on GitHub.
- requirements: xoftr/requirements.txt:3-13 (torch/torchvision excluded on purpose, lines 1-2).
- Colab L4 GPU is the user's stated target (not in repo). Notebook: xoftr/xoftr_pipeline.ipynb (33 cells, 17 code).

## 11. References and where found
| Reference | Link | Found in | Status |
|---|---|---|---|
| XoFTR paper | https://arxiv.org/abs/2404.09692 | docs/archive/01_pipeline_design.md:300; user message | confirmed by search results seen earlier in this session |
| XoFTR code | https://github.com/OnderT/XoFTR | xoftr/THIRD_PARTY.md:4 | in repo |
| CMX paper | https://arxiv.org/abs/2203.04838 | docs/archive/01_pipeline_design.md:313 | confirmed by search results seen earlier in this session |
| CMX code | https://github.com/huaaaliu/RGBX_Semantic_Segmentation | xoftr/THIRD_PARTY.md:15 | in repo |
| SegFormer paper | https://arxiv.org/abs/2105.15203 | not in repo | verified by web search today |
| MAGSAC++ paper | https://arxiv.org/abs/1912.05909 | not in repo (cv2.USAC_MAGSAC used: xoftr/wildfire/registration.py:95) | verified by web search today |
| MiT weights | https://huggingface.co/nvidia/mit-b0 (and mit-b2) | xoftr/THIRD_PARTY.md:26; xoftr/wildfire/weights.py:53 | in repo |
| HotSight | https://huggingface.co/datasets/hotsightdataset/HotSight | xoftr/THIRD_PARTY.md | in repo |

## 12. Open questions and conflicts
- No LICENSE file. No CITATION.cff. No author/contact in the repo. -> TODO.
- xoftr/THIRD_PARTY.md is stale: says MiT-B0 only (B2 also used), says data is "not redistributed in this project ZIP" (no ZIP exists), says weights are bundled in places. Not edited (outside allowed files).
- docs/archive/01_pipeline_design.md and docs/archive/02_hotsight_pipeline.md describe plans (FLAME 3 / GAN / Sigma / Mask2Former / DINOv2) that are not implemented; docs/README.md flags this.
- xoftr/README.md is a pointer only.
- config.json holds Colab-style absolute defaults (config.json:3-5,72); step 0 overwrites them. steps/00_make_config.py defaults the Colab workspace to the author's Drive folder.
- xoftr/xoftr_pipeline.ipynb hardcodes the author's Drive workspace in its first cell.
- run.py predates the step scripts (legacy).
- No committed secrets found (grep). Notebook has `GITHUB_TOKEN = ""` (empty) at xoftr/xoftr_pipeline.ipynb:30.
- Mermaid diagram could not be rendered locally.
