"""A2 step S0 - which RGB-thermal alignment should the fusion use? (no training, no labels)

  python ablations/A2_smoke_aware_fusion/check_alignment.py              # all frames + XoFTR under smoke on 120 frames
  python ablations/A2_smoke_aware_fusion/check_alignment.py --smoke-sample 0   # skip the smoke test

Compares, on every frame of the dataset:
  manual homography (the dataset's, fitted by an operator per frame range)
  XoFTR per frame  /  XoFTR pooled per frame range        x   matching CLAHE: none / RGB only
For each: share of frames XoFTR aligned itself, fallbacks, and the error at the hand-clicked landmarks
(points.json; only the ~40 frame ranges with clicked landmarks - grid-generated ranges are not independent of the
manual fit) next to the manual homography's own error on the same frames.
Then XoFTR per frame on smoky RGB (test smoke 0.6 and 0.9) on a fixed sample of frames: does matching survive smoke?
Writes <results>/studies/<split>/A2_smoke_aware_fusion/ALIGNMENT.md and alignment_check.json, and prints the
run.py flags for the recommended alignment.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import a2_settings  # noqa: F401  (keeps the A2 folder importable from tests)
from wildfire import study
from wildfire.common import write_json
from wildfire.registration import alignment_reports, summarize_reports

VARIANTS = [("manual homography", "provided", False),
            ("XoFTR per frame", "xoftr", False),
            ("XoFTR pooled per range", "xoftr_pooled", False),
            ("XoFTR per frame, RGB-CLAHE", "xoftr", "rgb"),
            ("XoFTR pooled per range, RGB-CLAHE", "xoftr_pooled", "rgb")]


def fmt(v, digits=2):
    return "n/a" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--split", default="graminoid", help="which audited manifest to read (all frames are used)")
    parser.add_argument("--smoke-sample", type=int, default=120, help="frames for the matching-under-smoke test (0 = skip)")
    args = parser.parse_args()
    base = study.load_base(args)
    split = study.split_list(args.split)[0]
    from wildfire.dataset import load_manifest
    cfg0 = study.configure(base, {}, split)
    study.ensure_manifest(cfg0)
    records = load_manifest(cfg0)
    out_dir = Path(base["output_root"]) / "studies" / split / "A2_smoke_aware_fusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    have_xoftr = study.xoftr_available()

    results, per_frame_clean = [], {}
    for label, method, clahe in VARIANTS:
        if method != "provided" and not have_xoftr:
            print(f"[skip] {label}: weights/weights_xoftr_640.ckpt missing")
            continue
        cfg = study.configure(base, {"registration.method": method, "registration.clahe": clahe}, split)
        print(f"\n[S0] {label}")
        reports = alignment_reports(cfg, records)
        if method == "xoftr":
            per_frame_clean[clahe] = reports
        summary = summarize_reports(reports)
        summary.update(label=label, method=method, clahe=clahe,
                       own_share=summary["accepted_without_fallback"] / max(1, summary["frames"]))
        results.append(summary)

    # Matching under smoke, on the frames where XoFTR aligns the CLEAR image (elsewhere it fails anyway, so smoke
    # could not be measured): how many does it still align, and how far from the manual fit?
    smoke = []
    if args.smoke_sample and have_xoftr:
        for clahe in (False, "rgb"):
            works = [r for r, rep in zip(records, per_frame_clean.get(clahe, [])) if rep["accepted"]]
            sample = works[::max(1, len(works) // args.smoke_sample)][:args.smoke_sample]
            if not sample:
                print(f"[S0] XoFTR aligns no clear frame with matching CLAHE {clahe or 'none'}: smoke test skipped")
                continue
            cfg = study.configure(base, {"registration.method": "xoftr", "registration.clahe": clahe}, split)
            for level in (0.6, 0.9):
                print(f"\n[S0] XoFTR under smoke {level:g}, matching CLAHE {clahe or 'none'} ({len(sample)} frames)")
                s = summarize_reports(alignment_reports(cfg, sample, "smoke", level))
                smoke.append({"clahe": clahe, "smoke": level, "frames": s["frames"],
                              "still_aligned": s["accepted_without_fallback"],
                              "own_share": s["accepted_without_fallback"] / max(1, s["frames"]),
                              "median_disagreement_accepted_only_px": s["median_disagreement_accepted_only_px"]})

    # Recommendation: among pooled XoFTR options, the lower landmark error; when no XoFTR frame has landmarks, the
    # closer agreement with the manual fit; then more frames aligned.
    def inf(v):
        return float("inf") if v is None else v
    pooled = [r for r in results if r["method"] == "xoftr_pooled"]
    best = min(pooled, key=lambda r: (inf(r["median_control_point_error_px"]),
                                      inf(r["median_disagreement_accepted_only_px"]), -r["own_share"]), default=None)
    manual = next((r for r in results if r["method"] == "provided"), None)
    warning = None
    if best and best["median_control_point_error_px"] is not None and best["median_supplied_control_point_error_px"]:
        if best["median_control_point_error_px"] > 2 * best["median_supplied_control_point_error_px"]:
            warning = ("XoFTR's landmark error is more than twice the manual homography's on the same frames: the fusion "
                       "would mostly be fed worse alignment. Report this, and compare with manual_alignment in run.py.")

    L = ["# A2 - S0: alignment check", "",
         "No training and no labels. 'Own' = frames aligned by XoFTR itself (not the fallback). Landmark error = median "
         "distance in full-resolution RGB pixels between the projected and the clicked landmark, on the frames where "
         "this method's own estimate was used and clicked landmarks exist; 'manual on same frames' is the dataset "
         "homography's error on exactly those frames.", "",
         "| Alignment | Frames | Own (XoFTR) | Fallback | Sync gap | Frames scored | Landmark error px | Manual on same frames px | Disagreement with manual, own frames px |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['label']} | {r['frames']} | {r['accepted_without_fallback']} ({100 * r['own_share']:.0f}%) | "
                 f"{r['fallback_to_supplied']} | {r['rejected_sync_gap']} | {r['frames_with_landmarks_scored']} | "
                 f"{fmt(r['median_control_point_error_px'])} | {fmt(r['median_supplied_control_point_error_px'])} | "
                 f"{fmt(r['median_disagreement_accepted_only_px'])} |")
    if smoke:
        L += ["", "## XoFTR per frame under smoke (test smoke on the RGB image)", "",
              "On the frames where XoFTR aligns the clear image: how many it still aligns with smoke added to the RGB, "
              "and the median disagreement with the manual homography on those frames.", "",
              "| Matching CLAHE | Smoke | Frames (aligned when clear) | Still aligned | Disagreement with manual px |",
              "|---|---|---|---|---|"]
        for s in smoke:
            L.append(f"| {s['clahe'] or 'none'} | {s['smoke']:g} | {s['frames']} | {s['still_aligned']} "
                     f"({100 * s['own_share']:.0f}%) | {fmt(s['median_disagreement_accepted_only_px'])} |")
        L += ["", "Where matching fails under smoke, the pooled homography of the frame range (fitted on all its "
              "frames; the cameras are rigidly mounted) is reused: that is what xoftr_pooled does."]
    if best:
        flags = f"--alignment {best['method']} --matching-clahe {best['clahe'] or 'none'}"
        L += ["", f"**Recommended for run.py:** {best['label']}  ->  `{flags}`"]
        print(f"\nRecommended alignment: {best['label']}   (run.py flags: {flags})")
    if manual:
        L += ["", f"Manual homography: dataset fit error median 2.03 px at landmarks (README); measured here on scored frames."]
    if warning:
        L += ["", f"**Warning:** {warning}"]
        print(f"[warning] {warning}")
    (out_dir / "ALIGNMENT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    write_json(out_dir / "alignment_check.json", {"variants": results, "smoke": smoke,
                                                  "recommended": None if not best else {"method": best["method"], "clahe": best["clahe"]},
                                                  "warning": warning})
    print(f"Wrote {out_dir / 'ALIGNMENT.md'}")


if __name__ == "__main__":
    main()
