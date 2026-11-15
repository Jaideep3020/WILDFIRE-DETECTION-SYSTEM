# Verification performed

Local platform: Windows, Python 3.12.9, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu.

- 14 pytest cases passed, including matching-pair exports with both nonempty and empty correspondence sets.
- All project Python files compiled successfully.
- Every notebook code cell compiled as Python.
- Real bundled XoFTR-640 checkpoint loaded strictly and completed inference.
- Official ImageNet MiT-B0 weights downloaded, converted and loaded into both CMX encoders
  with complete encoder parameter coverage.
- CMX, reliability-gated CMX and RGB baseline forward passes completed.
- A tiny synthetic run completed training, checkpoint resume, validation calibration,
  tiled evaluation and original-grid segmentation export.
- Zero thermal validity made gated predictions independent of thermal input.
- Invalid synchronization retained the sample and disabled thermal evidence.

Two upstream warnings remain: timm's legacy import path and torch.meshgrid's future
indexing requirement. Neither prevented these tests.

Not performed: full HotSight download/training, real dataset accuracy measurement,
Colab GPU execution, real-fog or hot-rock field validation. No accuracy result is claimed.

Run `python -m pytest -q` after setup to repeat the included tests in Colab.
