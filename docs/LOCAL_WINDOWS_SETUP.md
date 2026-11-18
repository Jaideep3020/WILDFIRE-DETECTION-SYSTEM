# Local Windows setup

Run pipeline commands from `xoftr/`. Keep the downloaded inputs and generated outputs in the ignored `workspace/` folder:

```text
WFD/
  .venv/                         Python environment
  workspace/
    HotSightDataset/Data/         951 hand-labeled RGB/thermal pairs
    cache/                        generated manifests and aligned-input cache
    results_quicktest/            quick-run outputs
    results/                      full-run outputs
  xoftr/
    weights/                      downloaded model weights
    local_config.json             machine-specific paths
```

The pipeline uses the original hand-labeled `Data/` tree. It does not use the Hugging Face viewer's Parquet previews or `PseudoLabeling/`.

## Install

Use Python 3.11, Git, and an NVIDIA driver for GPU runs. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r xoftr\requirements.txt
```

If `py -3.11` is unavailable, install Python 3.11 first. Select the CUDA wheel for your driver with the [official PyTorch installer](https://pytorch.org/get-started/locally/). Check GPU access:

On a machine with `uv`, a workspace-local Python can be installed with `uv python install 3.11 --install-dir workspace\python`, then use the installed `python.exe -m venv .venv`.

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Download inputs

The [HotSight dataset card](https://huggingface.co/datasets/hotsightdataset/HotSight) lists the original labeled `Data/` folder as about 12 GB. From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -U huggingface_hub
.\.venv\Scripts\hf.exe download hotsightdataset/HotSight --repo-type dataset --local-dir workspace\HotSightDataset --include "Data/*"
```

Place the public XoFTR checkpoint at `xoftr/weights/weights_xoftr_640.ckpt`; the [upstream XoFTR repository](https://github.com/OnderT/XoFTR) documents it. This setup used a [pinned Hugging Face mirror](https://huggingface.co/Realcat/imcui_checkpoints/blob/836bdc6bb4ae6175d68b846e164d4ba39579e7a7/xoftr/weights_xoftr_640.ckpt) with SHA-256 `6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67`. `bootstrap.py` downloads the MiT encoder weights separately.

## Configure and check

From `xoftr/`:

```powershell
cd xoftr
..\.venv\Scripts\python.exe steps\00_make_config.py --quick --workspace ..\workspace --batch-size 1
..\.venv\Scripts\python.exe bootstrap.py --skip-install
$env:TEMP=(Resolve-Path ..\workspace).Path
$env:TMP=$env:TEMP
..\.venv\Scripts\python.exe -m pytest -q
..\.venv\Scripts\python.exe steps\01_data.py --split both
..\.venv\Scripts\python.exe status.py
```

The quick configuration uses one epoch and batch size 1, a conservative starting point for an 8 GB GPU. Step 1 validates every labeled frame and writes reusable manifests. Once it passes, run `..\.venv\Scripts\python.exe run_all.py --quick` from `xoftr/`. For the full study, rerun step 0 without `--quick`, then run `run_all.py`. These experiments can take substantial GPU time; `status.py` shows the next step.
