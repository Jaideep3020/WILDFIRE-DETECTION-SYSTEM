"""List TEST frames that probably show real smoke next to visible fire, for a small real-smoke check (you confirm).

  python ablations/A2_smoke_aware_fusion/find_smoky_frames.py              # writes real_smoke_candidates.csv here

HotSight labels what is visible in RGB: smoke that hides the ground is "unknown", and smoke-producing material is
"smoldering". Fire hidden under dense smoke therefore has no label - but frames with visible Active fire AND a large
smoke-related share (unknown + smoldering) are frames where the model must find fire through or next to real smoke.
This script ranks such frames by that share. Open the listed overlay images (mask/fXXXXX_overlay.jpg, or the RGB),
keep the ones with clearly visible smoke, and copy their ids into real_smoke_frames.txt (one per line).
run.py then scores the main settings on exactly those frames (test_realsmoke).
Only the test split is listed (choices are never made on it); nothing is trained or tuned on these frames.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from wildfire import study


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--split", default="graminoid", help="held-out site whose TEST frames are listed")
    parser.add_argument("--min-active", type=float, default=0.1, help="minimum Active share of the frame, percent")
    parser.add_argument("--min-smoke", type=float, default=10.0, help="minimum unknown + smoldering share, percent")
    parser.add_argument("--top", type=int, default=60)
    parser.add_argument("--out", default=str(HERE / "real_smoke_candidates.csv"))
    args = parser.parse_args()
    base = study.load_base(args)
    split = study.split_list(args.split)[0]
    cfg = study.configure(base, {}, split)
    study.ensure_manifest(cfg)
    from wildfire.dataset import load_manifest
    rows = []
    for r in load_manifest(cfg):
        if r["split"] != "test":
            continue
        counts = r["class_counts"]
        total = max(1, sum(counts))
        share = [100 * c / total for c in counts]
        if share[0] >= args.min_active and share[1] + share[4] >= args.min_smoke:
            rows.append({"id": r["id"], "clip": r["clip"], "active_pct": round(share[0], 2),
                         "smoldering_pct": round(share[1], 2), "unknown_pct": round(share[4], 2),
                         "smoke_related_pct": round(share[1] + share[4], 2),
                         "overlay": str(Path(r["mask"]).with_name(Path(r["mask"]).stem + "_overlay.jpg"))})
    rows.sort(key=lambda x: (-x["unknown_pct"], -x["smoke_related_pct"]))
    rows = rows[:args.top]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "clip", "active_pct", "smoldering_pct", "unknown_pct",
                                               "smoke_related_pct", "overlay"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} candidate frames -> {args.out}")
    print(f"Check them by eye; put the confirmed ids (one per line) in {HERE / 'real_smoke_frames.txt'}")


if __name__ == "__main__":
    main()
