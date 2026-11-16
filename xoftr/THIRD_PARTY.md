# Source provenance

## XoFTR

- https://github.com/OnderT/XoFTR
- Source copied from the user's existing XoFTR-main/src folder, not claimed byte-identical to upstream HEAD.
- Checkpoint weights_xoftr_640.ckpt is NOT included in this repository; place it in weights/ (see README).
- Apache-2.0 license retained in vendor/xoftr/LICENSE.
- The pipeline imports only the model class and default configuration (`src/xoftr`, `src/config/default.py`). XoFTR matching
  runs through `wildfire/registration.py`; XoFTR fine-tuning (`wildfire/xoftr_finetune.py`) uses its own homography-supervised
  loss, not the upstream training utilities (Lightning datasets, losses), whose dependencies are not required.
- Our adapter deliberately avoids DataIOWrapper's global torch.set_grad_enabled(False).

## CMX

- https://github.com/huaaaliu/RGBX_Semantic_Segmentation
- Inspected upstream main revision: e251d860aebc2f583a6c4919877e6bebe7f1aff3.
- Bundled modules: models/encoders/dual_segformer.py, models/net_utils.py,
  models/decoders/MLPDecoder.py.
- MIT license retained in vendor/cmx/LICENSE.
- Adaptation: engine.logger dependency replaced by Python logging in dual_segformer.py.
- Reliability-gated stage traversal is implemented separately in wildfire/model.py.
  It is a proposed extension; the cmx mode uses the upstream feature traversal.

## MiT-B0 and MiT-B2 pretrained weights

- https://huggingface.co/nvidia/mit-b0 and https://huggingface.co/nvidia/mit-b2
- Downloaded and converted by `bootstrap.py` (`wildfire/weights.py`); not stored in this repository.
- Converted from the Hugging Face encoder naming scheme to official CMX/SegFormer names.
- Both branches receive the same ImageNet initialization; the fusion and segmentation
  decoder are trained for HotSight, not loaded from a claimed wildfire checkpoint.
- Exact revision and source/converted hashes: `weights/mit_b0_provenance.json` and `weights/mit_b2_provenance.json` (created by `bootstrap.py`).
- Refer to the upstream model card for the pretrained model's usage terms.

## HotSight

- https://huggingface.co/datasets/hotsightdataset/HotSight
- The dataset is not part of this repository; download it separately (README, section 4 "Data").
- The dataset revision is recorded in the dataset folder's `download_provenance.json` when it was downloaded with the Hugging Face tools.
- The inspected card describes the accompanying paper as under review and says licensing
  details will be added after review. Check the current card before redistribution.

## Frameworks

PyTorch, torchvision, timm, OpenCV, NumPy, Hugging Face Hub, Pillow, matplotlib,
einops, yacs and pytest are installed by requirements/bootstrap and retain their own licenses.
