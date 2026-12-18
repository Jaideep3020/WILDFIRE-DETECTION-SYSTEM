"""STEP 0 - write local_config.json (all paths and training lengths) for the other steps.

  python steps/00_make_config.py                 # full study settings
  python steps/00_make_config.py --quick         # 1-epoch settings, results go to results_quicktest/

Nothing is trained here; it only writes the settings file and checks that the inputs exist.
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    colab = Path("/content/drive/MyDrive").is_dir()
    p.add_argument("--workspace", default="/content/drive/MyDrive/Stego-Chaos/XOFTR" if colab else "workspace",
                   help="folder that holds HotSightDataset/ and the XoFTR checkpoint; results and the cache go inside it "
                        "(default: the Drive folder on Colab, ./workspace elsewhere)")
    p.add_argument("--cache-dir", default=None, help="aligned-input cache folder (default: /content/hotsight_cache on Colab, "
                   "<workspace>/cache elsewhere)")
    p.add_argument("--dataset-dir", default=None, help="default: <workspace>/HotSightDataset")
    p.add_argument("--results-name", default=None, help="default: results (results_quicktest with --quick)")
    p.add_argument("--data-mode", choices=["drive", "local"], default="drive",
                   help="drive: read HotSight directly from Drive (default, nothing is copied); "
                        "local: copy it to the Colab disk first (faster reads, repeated after every reset)")
    p.add_argument("--cache-on-drive", action="store_true",
                   help="keep the aligned-input cache on Drive (survives resets, slower training reads)")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--xoftr-epochs", type=int, default=None)
    p.add_argument("--study-epochs", type=int, default=None,
                   help="epochs for each run inside an ablation study (default 15; 1 with --quick)")
    p.add_argument("--study-seeds", type=int, nargs="+", default=None,
                   help="seeds for each ablation-study setting, e.g. --study-seeds 42 43 44 (default: 42 only); "
                        "results are reported as mean ± spread over the seeds")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if a GPU is available, else cpu)")
    p.add_argument("--out", default="local_config.json")
    args = p.parse_args()

    workspace = Path(args.workspace)
    cfg = json.loads((PROJECT / "config.json").read_text())
    dataset = str(Path(args.dataset_dir) if args.dataset_dir else workspace / "HotSightDataset")
    local_copy = "/content/HotSight" if colab else str(workspace / "HotSight_local")
    if args.cache_dir:
        cache = args.cache_dir
    elif args.cache_on_drive or not colab:
        cache = str(workspace / "cache")
    else:
        cache = "/content/hotsight_cache"
    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    cfg.update(data_root=dataset if args.data_mode == "drive" else local_copy, cache_root=cache,
               device=device, drive_data_root="" if args.data_mode == "drive" else dataset,
               output_root=str(workspace / (args.results_name or ("results_quicktest" if args.quick else "results"))))
    cfg["training"]["epochs"] = args.epochs if args.epochs else (1 if args.quick else 40)
    cfg["training"]["batch_size"] = args.batch_size
    cfg["studies"]["epochs"] = args.study_epochs if args.study_epochs else (1 if args.quick else 15)
    if args.study_seeds:
        cfg["studies"]["seeds"] = args.study_seeds
    cfg["xoftr_finetune"]["epochs"] = args.xoftr_epochs if args.xoftr_epochs else (1 if args.quick else 8)
    out = Path(args.out)
    out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print(f"Wrote {out.resolve()}")
    print(f"  dataset           : {cfg['data_root']}" + ("  (read directly from Drive)" if args.data_mode == "drive"
                                                         else f"  (copied from {cfg['drive_data_root']})"))
    print(f"  aligned cache     : {cfg['cache_root']}")
    print(f"  results           : {cfg['output_root']}")
    print(f"  device            : {cfg['device']}" + ("  (CPU: fine for tests and small checks, far too slow for the full study)"
                                                      if cfg["device"] == "cpu" else ""))
    print(f"  epochs            : segmentation {cfg['training']['epochs']} (final runs), "
          f"{cfg['studies']['epochs']} per ablation-study run, XoFTR fine-tuning {cfg['xoftr_finetune']['epochs']}")
    print(f"  study seeds       : {', '.join(map(str, cfg['studies']['seeds']))}; study checkpoints kept by "
          f"validation {cfg['studies']['select_metric']}")
    ok = True
    if not (Path(dataset) / "Data" / "samples.csv").exists():
        print(f"  [!] {dataset}/Data/samples.csv not found - check --dataset-dir")
        ok = False
    if not (PROJECT / "weights" / "weights_xoftr_640.ckpt").exists():
        print(f"  [!] weights/weights_xoftr_640.ckpt missing - copy it from {workspace} into xoftr/weights/; XoFTR steps need it")
        ok = False
    print("  inputs OK" if ok else "  fix the items marked [!] before the next step")


if __name__ == "__main__":
    main()
