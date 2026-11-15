"""Create the portable Colab ZIP and record bundled source/weight checksums."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
SKIP = {"__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints"}


def included(path):
    return (not any(part in SKIP for part in path.relative_to(ROOT).parts)
            and path.suffix not in {".pyc", ".pyo"}
            and path.name not in {"local_config.json", "environment.json", "environment.freeze.txt", "bundle_manifest.json"})


def main():
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p))
    manifest = {}
    for path in files:
        manifest[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    target = ROOT / "bundle_manifest.json"
    target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = ROOT.parent / "wildfire_colab_v2.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for path in files + [target]:
            z.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    print(f"Created {archive} ({archive.stat().st_size / 1024**2:.1f} MiB; {len(files)+1} files)")


if __name__ == "__main__":
    main()
