"""Per-step progress records, saved to <output_root>/progress/ so every stage can be tracked on Drive.

Each step script writes progress/<step>__<split>.json (status, timing, per-item results) and appends
one line per event to progress_log.csv. `python status.py` reads them.
"""
from __future__ import annotations

import csv
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from .common import read_json, retry_io, write_json


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def code_version():
    """Short git commit of the code that produced a result (None outside a git checkout)."""
    try:
        import subprocess
        here = Path(__file__).resolve().parent
        out = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def record_path(root, step, split):
    return Path(root) / "progress" / f"{step}__{split or 'all'}.json"


def log_event(root, step, split, event, detail=""):
    path = Path(root) / "progress_log.csv"
    def action():
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["time", "step", "split", "event", "detail"])
            writer.writerow([now(), step, split or "all", event, str(detail)[:500]])
    retry_io(action)


class Tracker:
    def __init__(self, root, step, split, info):
        self.root, self.step, self.split = Path(root), step, split
        self.record = {"step": step, "split": split or "all", "status": "running", "started": now(),
                       "finished": None, "code_version": code_version(), "info": info, "items": {}}
        self.save()
        log_event(root, step, split, "start", info)

    def save(self):
        self.record["updated"] = now()
        write_json(record_path(self.root, self.step, self.split), self.record)

    def item(self, name, status, detail=""):
        """Record the outcome of one unit of work (an image set, a model, a variant...)."""
        self.record["items"][name] = {"status": status, "detail": str(detail)[:300], "time": now()}
        self.save()
        log_event(self.root, self.step, self.split, f"item_{status}", f"{name} {detail}")

    def close(self, status):
        self.record["status"] = status
        self.record["finished"] = now()
        self.save()
        log_event(self.root, self.step, self.split, status, "")


@contextmanager
def track(root, step, split=None, **info):
    tracker = Tracker(root, step, split, info)
    try:
        yield tracker
    except BaseException as error:
        tracker.record["error"] = f"{type(error).__name__}: {error}"
        tracker.close("failed" if not isinstance(error, KeyboardInterrupt) else "interrupted")
        if not isinstance(error, (KeyboardInterrupt, SystemExit)):
            traceback.print_exc()
        raise
    else:
        bad = [k for k, v in tracker.record["items"].items() if v["status"] in ("failed", "skipped")]
        tracker.close("done_with_problems" if bad else "done")
        print(f"\n[{step}{'/' + split if split else ''}] finished: "
              f"{'done' if not bad else 'done with problems in: ' + ', '.join(bad)}")


def load_all(root):
    records = []
    for path in sorted((Path(root) / "progress").glob("*.json")):
        try:
            records.append(read_json(path))
        except Exception:
            continue
    return records
