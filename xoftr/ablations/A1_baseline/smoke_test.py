"""Score the trained A1 models on the test site under synthetic smoke (no training).

  python ablations/A1_baseline/smoke_test.py                       # smoke levels 0.6 and 0.8 (levels 3 and 4)
  python ablations/A1_baseline/smoke_test.py --levels 0.2 0.4 0.6 0.8 1.0

Smoke = wildfire.dataset.corrupt_rgb(kind="smoke"): a patchy plume (4-octave noise) blended toward light grey with
the atmospheric-scattering model, on the RGB image only; the thermal image stays clean. The same image always gets
the same smoke, so both models see identical smoke. Thresholds are the ones calibrated on clean validation.

Writes <results>/<run>/evaluation/test_smoke_<level>/ for each run, and a values-only summary to
ablations/A1_baseline/results/smoke/ (SMOKE.md, smoke_summary.json, one metrics.json per run and level).
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from wildfire import study
from wildfire.common import normalize_config, read_json, write_json
from wildfire.studies import fmt, signed, summary

ROLES = (("baseline", "RGB only"), ("multimodal", "RGB + thermal"))


def a1_runs(root):
    """Run folders of the first A1 run, from its study record (graminoid held out)."""
    for path in (root / "studies" / "studies_state.json", root / "studies" / "graminoid" / "studies_state.json"):
        if path.exists():
            out = {}
            for r in read_json(path)["studies"]["A1"]["runs"]:
                name = r.get("run_name") or (r.get("run_names") or [None])[0]
                out[r["role"]] = root / name
            return out
    raise SystemExit("No A1 study record found; run ablations/A1_baseline/run.py first.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--levels", type=float, nargs="+", default=[0.6, 0.8])
    parser.add_argument("--out", default=str(HERE / "results" / "smoke"))
    args = parser.parse_args()
    from wildfire.evaluate import evaluate
    base = study.load_base(args)
    root = Path(base["output_root"])
    runs = a1_runs(root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for role, label in ROLES:
        folder = runs[role]
        cfg = read_json(folder / "config.json")
        for key in ("data_root", "cache_root", "output_root", "device", "drive_data_root"):
            cfg[key] = base[key]
        cfg = normalize_config(cfg)
        records = study.prepare(cfg)                       # reuses the existing aligned cache
        table[role] = {"clean": summary(read_json(folder / "evaluation" / "test" / "metrics.json"))}
        for level in args.levels:
            target = folder / "evaluation" / f"test_smoke_{level:g}" / "metrics.json"
            if not target.exists():
                start = time.time()
                evaluate(cfg, records, corruption="smoke", severity=level, save_outputs=False)
                print(f"[smoke] {label} level {level:g}: {time.time() - start:.0f} s")
            table[role][f"{level:g}"] = summary(read_json(target))
            dest = out / role / f"test_smoke_{level:g}"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, dest / "metrics.json")
    write_json(out / "smoke_summary.json", {"levels": args.levels, "runs": {r: runs[r].name for r, _ in ROLES},
                                            "results": table})
    write_report(out, table, args.levels)


def write_report(out, table, levels):
    keys = [("active_recall", "Active pixel recall"), ("active_frame_recall", "Active frame recall"),
            ("active_precision", "Active precision"), ("smoldering_recall", "Smoldering recall"), ("mIoU", "mIoU")]
    cols = ["clean", *[f"{l:g}" for l in levels]]
    L = ["# A1 models under synthetic smoke (test site: Graminoid)", "",
         "No training: the A1 checkpoints scored on the test images with smoke added to the RGB image only (thermal "
         "stays clean). Smoke levels: " + ", ".join(f"{l:g}" for l in levels) + " (opacity = level x 1.6 x patch "
         "density, capped at 0.97). Alarm thresholds calibrated on clean validation. One seed.", ""]
    for key, name in keys:
        L += [f"## {name}", "", "| Run | " + " | ".join("clean" if c == "clean" else f"smoke {c}" for c in cols)
              + " | Change clean → heaviest |", "|---" * (len(cols) + 2) + "|"]
        for role, label in ROLES:
            vals = [(table[role].get(c) or {}).get(key) for c in cols]
            drop = None if None in (vals[0], vals[-1]) else vals[-1] - vals[0]
            L.append(f"| {label} | " + " | ".join(fmt(v) for v in vals) + f" | {signed(drop)} |")
        a = [(table["multimodal"].get(c) or {}).get(key) for c in cols]
        b = [(table["baseline"].get(c) or {}).get(key) for c in cols]
        L.append("| Thermal minus RGB | " + " | ".join(signed(None if x is None or y is None else x - y)
                                                     for x, y in zip(a, b)) + " | |")
        L.append("")
    L += ["Synthetic smoke shows relative robustness (does fusion degrade less than RGB?), not performance in real smoke."]
    (out / "SMOKE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {out / 'SMOKE.md'}")


if __name__ == "__main__":
    main()
