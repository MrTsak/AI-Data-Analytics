"""Regenerate web/data/coverage.json alone, without training or exporting any model.

Usage:  python -m scripts.export_coverage [--check]

Needs the original dataset (data/sample.csv, identified by its SHA-256 in config/pipeline.json) and stops
otherwise. It applies the frozen split and builds the coverage export from the training partition only,
exactly as scripts/export_web.py does; the test partition is discarded unread. No model is fitted, and no
other file in web/data is read for the export except form.json (the form's input ranges).

Writing updates only the "coverage.json" entry (sha256 and bytes) of reproducibility/manifest.json. Every
other manifest entry, and every other export, is left byte for byte as it is. With --check nothing is
written: the command reports whether the published file matches a fresh build.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.config import FrozenConfigError, load_config, sha256_file  # noqa: E402
from analysis.coverage import build_coverage  # noqa: E402
from analysis.data import load_dataset  # noqa: E402
from analysis.models import split  # noqa: E402

PUBLISHED = ROOT / "web" / "data"
MANIFEST = ROOT / "reproducibility" / "manifest.json"


def build_text(cfg: dict) -> str:
    path = ROOT / cfg["dataset"]["file"]
    if sha256_file(path) != cfg["dataset"]["sha256"]:
        raise FrozenConfigError(f"{path} is not the frozen dataset; coverage.json is published from it only")
    ds = load_dataset(path)
    X_train, X_test, y_train, y_test, fill = split(ds, cfg)
    del X_test, y_test  # the test partition is never used for coverage
    if (len(X_train), int(y_train.sum())) != (cfg["split"]["rows_train"], cfg["split"]["positives_train"]):
        raise FrozenConfigError("the training partition does not match config/pipeline.json")
    form = json.loads((PUBLISHED / "form.json").read_text())["numeric"]
    return json.dumps(build_coverage(X_train.fillna(fill), y_train, cfg["coverage"], form), separators=(",", ":"))


def main(argv: list[str]) -> int:
    cfg = load_config()
    text = build_text(cfg)
    target = PUBLISHED / "coverage.json"
    new_sha = hashlib.sha256(text.encode()).hexdigest()
    old_sha = sha256_file(target) if target.exists() else None
    if "--check" in argv:
        print(f"published {old_sha}\nrebuilt   {new_sha}\n{'match' if old_sha == new_sha else 'DIFFERENT'}")
        return 0 if old_sha == new_sha else 1
    target.write_text(text)
    manifest = json.loads(MANIFEST.read_text())
    entry = manifest["files"]["coverage.json"]
    entry["sha256"], entry["bytes"] = new_sha, len(text.encode())
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"coverage.json {old_sha} -> {new_sha} ({entry['bytes']} bytes); manifest entry updated")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
