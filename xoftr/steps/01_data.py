"""STEP 1 - audit HotSight (read directly from Drive by default) and save the audit to Drive.

  python steps/01_data.py --split both

Checks the official split counts, mask format, recovered thermal frames and homography ranges, and
checks that no burn site leaks between train and test. Writes the audited manifest to the local cache.
The audit (reads every file once) is needed only ONCE per dataset copy or version. It is saved under
<results>/manifests/ with paths relative to the dataset folder, so it is reused automatically after a Colab reset, on
another machine, and on every later run of this step. Use --force only if the dataset files changed.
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
    parser.add_argument("--force", action="store_true",
                        help="re-audit even if a saved audit exists (use after the dataset changed or was replaced)")
    args = parser.parse_args()
    base = study.load_base(args)
    root = base["output_root"]
    for split in study.split_list(args.split):
        cfg = study.configure(base, {}, split)
        with progress.track(root, "01_data", split, source=cfg.get("drive_data_root"), local=cfg["data_root"]) as t:
            download_dataset(cfg)
            t.item("copy", "done", cfg["data_root"])
            audit = Path(cfg["cache_root"]) / f"audit_{split}.json"
            if not args.force and study.restore_audit(cfg):
                t.item("audit", "done", "reused the saved audit (use --force to redo it)")
                print(f"Reused the saved audit for {split} (the dataset is unchanged at {cfg['data_root']}).\n"
                      "Pass --force to audit again.")
            else:
                records = build_manifest(cfg)
                t.item("audit", "done", f"{len(records)} pairs; {audit}")
            print(audit.read_text())


if __name__ == "__main__":
    main()
