"""Install lightweight requirements and fetch MiT weights. Run in a fresh Colab runtime."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--backbones", default="mit_b0,mit_b2")
    args = parser.parse_args()
    if not args.skip_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")], check=True)
    import torch
    import torchvision
    from wildfire.common import file_sha, load_config, write_json
    from wildfire.weights import ensure_mit_weights
    print(f"Python={sys.version.split()[0]} torch={torch.__version__} torchvision={torchvision.__version__} CUDA={torch.cuda.is_available()}")
    (ROOT / "weights").mkdir(exist_ok=True)
    xoftr = ROOT / "weights" / "weights_xoftr_640.ckpt"
    if not xoftr.is_file():
        print("WARNING: weights/weights_xoftr_640.ckpt is missing. XoFTR registration experiments will be "
              "skipped; supplied-homography experiments still run. Copy the checkpoint into weights/ to enable them.")
    from wildfire.model import WildfireCMX
    for backbone in [b for b in args.backbones.split(",") if b]:
        ensure_mit_weights(backbone)
        cfg = load_config(ROOT / "config.json")
        cfg["model"]["backbone"] = backbone
        from wildfire.common import normalize_config
        model = WildfireCMX(normalize_config(cfg))  # fails early if the weight mapping is broken
        print(f"CMX {backbone} initialized: {sum(p.numel() for p in model.parameters()):,} parameters")
    write_json(ROOT / "environment.json", {"python": sys.version, "torch": torch.__version__,
        "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "xoftr_sha256": file_sha(xoftr) if xoftr.is_file() else None})
    print("Setup complete.")


if __name__ == "__main__":
    main()
