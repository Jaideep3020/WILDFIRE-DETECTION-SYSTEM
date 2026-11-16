"""Check that this machine is ready to run the pipeline, and say how to fix anything that is not.

  python check_setup.py                              # packages, GPU, weights
  python check_setup.py --workspace /path/to/workspace   # also the dataset, checkpoint and free disk space

Prints [ok] / [warn] / [fail] lines. Exit code 1 only for hard failures (Python or a required package is missing).
No data is read beyond checking that files exist; nothing is downloaded or installed.
"""
import argparse
import importlib
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
PACKAGES = [("torch", None), ("torchvision", None), ("numpy", None), ("cv2", "opencv-python-headless"), ("PIL", "Pillow"),
            ("timm", "timm==1.0.15"), ("einops", None), ("yacs", None), ("tqdm", None), ("matplotlib", None),
            ("huggingface_hub", "huggingface-hub"), ("safetensors", None), ("pytest", None)]
failures = warnings = 0


def report(level, text, fix=None):
    global failures, warnings
    failures += level == "fail"
    warnings += level == "warn"
    print(f"[{level}] {text}" + (f"\n       fix: {fix}" if fix else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", default=None, help="folder holding HotSightDataset/ and weights_xoftr_640.ckpt")
    args = parser.parse_args()

    if sys.version_info >= (3, 10):
        report("ok", f"Python {sys.version.split()[0]}")
    else:
        report("fail", f"Python {sys.version.split()[0]} is too old", "install Python 3.10 or newer")

    versions = {}
    for module, package in PACKAGES:
        try:
            versions[module] = getattr(importlib.import_module(module), "__version__", "?")
        except Exception as error:
            hint = ("install PyTorch first: https://pytorch.org/get-started/locally/" if module in ("torch", "torchvision")
                    else f"pip install -r requirements.txt   (needs {package or module})")
            report("fail", f"cannot import {module}: {type(error).__name__}", hint)
    if versions:
        print("       versions: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    if versions.get("timm") not in (None, "1.0.15"):
        report("warn", f"timm {versions['timm']} found; the project pins 1.0.15", "pip install timm==1.0.15")

    if "torch" in versions:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gb = props.total_memory / 1024 ** 3
            report("ok", f"GPU: {props.name}, {gb:.1f} GB memory")
            if gb < 20:
                report("warn", f"{gb:.1f} GB is below the 24 GB the default settings were written for",
                       "step 0: --batch-size 2; set xoftr_finetune.batch_size to 2 in local_config.json; skip MiT-B2 at first "
                       "(these are untested starting points)")
        else:
            report("warn", "no CUDA GPU found: tests and tiny checks work, the real study is far too slow on CPU",
                   "use Google Colab or a machine with an NVIDIA GPU; for a GPU install the CUDA build of PyTorch")

    weights = PROJECT / "weights"
    for name, hint in (("mit_b0_imagenet.pth", "python bootstrap.py --skip-install"), ("mit_b2_imagenet.pth", "python bootstrap.py --skip-install"),
                       ("weights_xoftr_640.ckpt", "copy weights_xoftr_640.ckpt into xoftr/weights/ (see README, section 9 "Installation")")):
        if (weights / name).is_file():
            report("ok", f"weights/{name}")
        else:
            report("warn", f"weights/{name} not found", hint)

    config = PROJECT / "local_config.json"
    print(f"[info] settings file: {'found' if config.is_file() else 'not written yet (python steps/00_make_config.py)'}")

    if args.workspace:
        ws = Path(args.workspace)
        data = ws / "HotSightDataset" / "Data"
        if all((data / n).is_file() for n in ("samples.csv", "splits_graminoid.csv", "splits_canopy.csv")):
            report("ok", f"HotSight dataset found in {ws / 'HotSightDataset'}")
        else:
            report("warn", f"HotSight not found in {ws / 'HotSightDataset'} (needs Data/samples.csv and the two splits_*.csv)",
                   "download the original labelled Data/ folder from the dataset page (see README, section 4 "Data")")
        if (ws / "weights_xoftr_640.ckpt").is_file():
            report("ok", "weights_xoftr_640.ckpt in the workspace")
        else:
            report("warn", f"weights_xoftr_640.ckpt not in {ws}", "download the 640 checkpoint from the XoFTR project")
        probe = ws if ws.exists() else ws.parent if ws.parent.exists() else Path.cwd()
        free = shutil.disk_usage(probe).free / 1024 ** 3
        level = "ok" if free >= 40 else "warn"
        report(level, f"{free:.0f} GB free where results will be written",
               None if level == "ok" else "results (checkpoints, matches, masks) can need tens of GB; free space or choose another --workspace")

    print(f"\n{failures} failure(s), {warnings} warning(s).")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
