"""STEP 18 - copy the SMALL result files into the repository so they can be committed to GitHub.

  python steps/18_export_results.py                    # copies into <repo>/published_results/<results folder name>/
  python steps/18_export_results.py --dry-run          # only list what would be copied
  python steps/18_export_results.py --max-file-mb 3

Copied: ONLY VALUES (CSV / JSON / Markdown / text): the summary tables and reports (including ABLATION_REPORT.md that
explains the baseline and every ablation), progress records, the dataset audit summary, XoFTR fine-tuning history, and per
run: config, training history, thresholds, test metrics, per-image scores, confusion matrices (numbers), PR curves.
NOT copied (keep them on Drive): segmentation outputs (masks, overlays, uncertainty maps, region files), any images,
checkpoints (*.pt, *.pth, *.ckpt), matches (*.npz), matching_pairs/, preprocessed/, match_cache/.
Optional: --examples N also copies N example overlay images per run (off by default).
Files above --max-file-mb are skipped and listed. Writes <out>/_export_info.json (counts, sizes, code version).
It also writes RESULTS_TABLE.md and puts that single table into the README between the RESULTS markers
(skip with --no-readme). After it finishes, the script prints the git commands to commit and push.
"""
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from wildfire import study
from wildfire.progress import code_version

SKIP_DIRS = {"matching_pairs", "preprocessed", "match_cache"}
SKIP_SUFFIX = {".pt", ".pth", ".ckpt", ".npz", ".tmp"}
KEEP_SUFFIX = {".csv", ".json", ".md", ".txt"}   # numbers and text only: no images


def candidates(root, examples):
    """Yield (relative path) of every file worth publishing."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        parts = rel.parts
        if parts[0] in SKIP_DIRS or path.suffix in SKIP_SUFFIX:
            continue
        if "predictions" in parts:
            continue   # handled below: only a few examples
        if parts[0] == "manifests" and path.name.startswith("manifest_"):
            continue   # the full audit manifest is large; the audit summary is kept
        if path.suffix in KEEP_SUFFIX:
            yield rel
    if examples > 0:
        for predictions in sorted(root.glob("*/evaluation/*/predictions")):
            for image in sorted(p for p in predictions.iterdir() if p.is_dir())[:examples]:
                overlay = image / "overlay.jpg"
                if overlay.is_file():
                    yield overlay.relative_to(root)


def main():
    parser = study.common_parser(__doc__)
    parser.add_argument("--out", default=None, help="destination folder (default: <repo>/published_results/<results folder name>)")
    parser.add_argument("--max-file-mb", type=float, default=5.0, help="skip files larger than this")
    parser.add_argument("--examples", type=int, default=0, help="optionally copy N example overlay images per run that saved predictions (default 0: values only)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--readme", default=None, help="README to update with the single results table (default: <repo>/README.md)")
    parser.add_argument("--no-readme", action="store_true", help="do not touch the README")
    args = parser.parse_args()
    base = study.load_base(args)
    root = Path(base["output_root"])
    if not root.is_dir():
        raise SystemExit(f"Results folder not found: {root}")
    out = Path(args.out) if args.out else PROJECT.parent / "published_results" / root.name
    limit = int(args.max_file_mb * 1024 * 1024)

    copied, skipped_large, total = [], [], 0
    for rel in candidates(root, args.examples):
        size = (root / rel).stat().st_size
        if size > limit:
            skipped_large.append((rel.as_posix(), size))
            continue
        copied.append((rel, size))
        total += size
        if not args.dry_run:
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, target)

    print(f"{'Would copy' if args.dry_run else 'Copied'} {len(copied)} files ({total / 1e6:.1f} MB) "
          f"from {root.name} to {out}")
    for rel, size in skipped_large:
        print(f"  skipped (over {args.max_file_mb:g} MB): {rel} ({size / 1e6:.1f} MB)")
    if not copied:
        print("Nothing to copy yet: run the steps first (see status.py).")
        return
    if not args.dry_run:
        info = {"source_folder": root.name, "exported": time.strftime("%Y-%m-%d %H:%M:%S"), "code_version": code_version(),
                "files": len(copied), "megabytes": round(total / 1e6, 2),
                "skipped_large": [r for r, _ in skipped_large],
                "not_copied": "checkpoints, matches, matching_pairs/, preprocessed/, match_cache/, full predictions"}
        (out / "_export_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        table = study.results_table_markdown(root)
        if table is None:
            print("No final results yet (step 15 not done): the README results table was not updated.")
        else:
            (out / "RESULTS_TABLE.md").write_text(table + "\n", encoding="utf-8")
            if not args.no_readme:
                readme = Path(args.readme) if args.readme else PROJECT.parent / "README.md"
                try:
                    source = out.resolve().relative_to(PROJECT.parent.resolve()).as_posix()
                except ValueError:
                    source = out.name
                note = (f"Source: `{source}/ablation_summary.csv` (full numbers) and `{source}/ABLATION_REPORT.md` "
                        f"(the baseline and every ablation explained). Exported {info['exported']} from commit `{info['code_version']}`; "
                        "single runs (one seed each), differences may be noise.")
                done = study.update_readme_results(readme, table, note)
                print(f"README results table {'updated: ' + str(readme) if done else 'NOT updated (README or its RESULTS markers not found)'}")
        rel_out = out.resolve().relative_to(PROJECT.parent.resolve()) if out.resolve().is_relative_to(PROJECT.parent.resolve()) else out
        try:   # a .gitignore rule could silently hide the export from `git add`
            import subprocess
            ignored = subprocess.run(["git", "-C", str(PROJECT.parent), "check-ignore", "-q", str((out / "_export_info.json").resolve())],
                                     capture_output=True).returncode == 0
        except Exception:
            ignored = False
        if ignored:
            print("\nWARNING: git ignores this folder (a .gitignore rule matches it). Run `git pull` to get the fixed .gitignore, "
                  "or add the files with `git add -f`.")
        print("\nNext (run from the repository folder):")
        print(f"  git switch -c results/{root.name}")
        print(f"  git add {rel_out.as_posix()} README.md")
        print(f"  git commit -m \"Add {root.name} results\"")
        print("  git push <url-with-token> results/" + root.name + "   (see README, 'Publishing results')")


if __name__ == "__main__":
    main()
