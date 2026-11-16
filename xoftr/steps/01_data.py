"""STEP 1 - audit HotSight (read directly from Drive by default) and save the audit to Drive.

  python steps/01_data.py --split both

Checks the official split counts, mask format, recovered thermal frames and homography ranges, and
checks that no burn site leaks between train and test. Writes the audited manifest to the local cache.
With the default Drive mode nothing is copied; the audit (reads every file once) is saved under
<results>/manifests/ and restored automatically after a Colab reset, so later steps work without rerunning it.
With `00_make_config.py --data-mode local` the data is copied to the Colab disk first (~45 min, repeated
after every reset).

Saved: <results>/progress/01_data__<split>.json, local manifest + audit JSON in the cache folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import progress, study
from wildfire.dataset import build_manifest, download_dataset


def main():
    parser = study.common_parser(__doc__, default_split="both")
    args = parser.parse_args()
    base = study.load_base(args)
    root = base["output_root"]
    for split in study.split_list(args.split):
        cfg = study.configure(base, {}, split)
        with progress.track(root, "01_data", split, source=cfg.get("drive_data_root"), local=cfg["data_root"]) as t:
            download_dataset(cfg)
            t.item("copy", "done", cfg["data_root"])
            records = build_manifest(cfg)
            audit = Path(cfg["cache_root"]) / f"audit_{split}.json"
            t.item("audit", "done", f"{len(records)} pairs; {audit}")
            print(audit.read_text())


if __name__ == "__main__":
    main()
