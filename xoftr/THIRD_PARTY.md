# Source provenance

## XoFTR

- https://github.com/OnderT/XoFTR
- Source copied from the user's existing XoFTR-main/src folder, not claimed byte-identical to upstream HEAD.
- Checkpoint weights_xoftr_640.ckpt is NOT included in this repository; place it in weights/ (see README).
- Apache-2.0 license retained in vendor/xoftr/LICENSE.
- Only the inference model and configuration are imported by this pipeline; the original
  training utilities and their old dependencies are not required.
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

## MiT-B0 pretrained weights

- https://huggingface.co/nvidia/mit-b0
- Converted from the Hugging Face encoder naming scheme to official CMX/SegFormer names.
- Both branches receive the same ImageNet initialization; the fusion and segmentation
  decoder are trained for HotSight, not loaded from a claimed wildfire checkpoint.
- Exact revision and source/converted hashes: weights/mit_b0_provenance.json.
- Refer to the upstream model card for the pretrained model's usage terms.

## HotSight

- https://huggingface.co/datasets/hotsightdataset/HotSight
- Images are downloaded by the user in Colab and not redistributed in this project ZIP.
- Dataset revision is recorded in download_provenance.json.
- The inspected card describes the accompanying paper as under review and says licensing
  details will be added after review. Check the current card before redistribution.

## Frameworks

PyTorch, torchvision, timm, OpenCV, NumPy, Hugging Face Hub, Pillow, matplotlib,
einops, yacs and pytest are installed by requirements/bootstrap and retain their own licenses.
