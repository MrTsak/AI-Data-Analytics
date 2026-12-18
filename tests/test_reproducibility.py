"""Published files against the reproducibility record, and the privacy of every export. No dataset needed.

Logistic Regression is frozen: its published file must keep its exact bytes. The other exports must
match the hashes in config/pipeline.json and reproducibility/manifest.json, which
scripts/verify_frozen.py checks against a refit from the raw dataset.
"""
import hashlib
import json
import re
import subprocess

import pytest

from analysis.config import ROOT, load_config, sha256_file
from scripts.export_evaluation import FILES as EVALUATION_FILES
from scripts.export_web import FILES
from tests.conftest import WEB_DATA

CFG = load_config()
MANIFEST = json.loads((ROOT / "reproducibility" / "manifest.json").read_text())


def test_published_logistic_regression_is_preserved_byte_for_byte():
    assert sha256_file(WEB_DATA / "model_lr.json") == CFG["models"]["lr"]["export_sha256"] == \
        "19ddc7fd33cbaeb3c78f156f06b422296c42899d5829520f11c003eb55767900"


@pytest.mark.parametrize("key", ["lr", "rf", "gam"])
def test_published_models_are_the_frozen_exports(key):
    m = CFG["models"][key]
    assert sha256_file(ROOT / m["export"]) == m["export_sha256"]


def test_manifest_matches_the_published_files():
    assert sorted(MANIFEST["files"]) == sorted(FILES)
    for name, rec in MANIFEST["files"].items():
        b = (WEB_DATA / name).read_bytes()
        assert hashlib.sha256(b).hexdigest() == rec["sha256"], name
        assert len(b) == rec["bytes"] and rec["schema"] == CFG["export_schemas"].get(name, "unversioned"), name
    for name in ("model_lr.json", "model_rf.json", "model_gam.json", "models.json", "parity.json", "coverage.json"):
        assert MANIFEST["files"][name]["schema"] != "unversioned", name
    assert MANIFEST["config_sha256"] == sha256_file(ROOT / "config" / "pipeline.json")
    assert MANIFEST["dataset_sha256"] == CFG["dataset"]["sha256"] and MANIFEST["frozen_dataset"] is True
    assert MANIFEST["cross_validation"]["folds_sha256"] == CFG["cross_validation"]["folds_sha256"]
    assert set(MANIFEST["versions"]) == {"python", "numpy", "pandas", "scikit-learn", "scipy"}


def test_verification_report_passed_for_these_files():
    report = json.loads((ROOT / "reproducibility" / "verification.json").read_text())
    assert report["all_passed"] and len(report["checks"]) >= 25
    names = {c["check"] for c in report["checks"]}
    assert "cross-validation folds" in names and "dataset hash" in names
    hashes = {c.get("sha256") for c in report["checks"]}
    for key in ("rf", "gam"):
        assert CFG["models"][key]["export_sha256"] in hashes


def test_historical_baseline_is_recorded():
    h = json.loads((ROOT / "reproducibility" / "historical_rf_depth7.json").read_text())
    assert h["export_sha256"] == CFG["historical_baseline"]["rf_depth7"]["export_sha256"]
    assert h["params"]["max_depth"] == 7
    # The values the two-model dashboard published (rounded to 4 decimals) on master at 7095b72.
    assert (round(h["metrics"]["auc"], 4), round(h["metrics"]["recall"], 4), round(h["metrics"]["precision"], 4)) == (0.9631, 0.6798, 1.0)


def test_coverage_validation_report_supports_the_published_rule():
    v = json.loads((ROOT / "reproducibility" / "coverage_validation.json").read_text())
    final = "final (adds the isolated-value condition)"
    assert v["full_training_partition"]["blood_glucose_level"][final] == {"transition_gaps": ["100-126", "200-220"], "isolated_values": ["158"]}
    for resample in ("cross-validation training folds (15)", "bootstrap resamples (200)"):
        g = v["frequency_flagged"][resample]["blood_glucose_level"][final]
        assert g["transition_gaps"] == {"100-126": 1.0, "200-220": 1.0} and g["isolated_values"] == {"158": 1.0}


# ---------- privacy ----------

FORBIDDEN_KEYS = {"sample", "samples", "rows", "records", "raw", "patient", "patients", "patient_id", "record_id", "counts"}


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


def _without_lab_pair_counts(name, data):
    """The one authorised aggregate under a "counts" key (I5B): coverage.json's training-record counts per exact
    HbA1c x glucose pair. It is checked here instead: a flat map of "<HbA1c>|<glucose>" to a count of at least
    10 (or "<10"), with no outcome and nothing nested."""
    if name != "coverage.json":
        return data
    pairs = data["pairs"]
    assert set(pairs) == {"key", "small_count", "counts"}
    for k, n in pairs["counts"].items():
        h, g = k.split("|")
        float(h), float(g)
        assert (isinstance(n, int) and n >= 10) or n == "<10", (k, n)
    return {**data, "pairs": {k: v for k, v in pairs.items() if k != "counts"}}


def test_no_published_file_contains_record_level_data():
    for name in FILES + EVALUATION_FILES:
        keys = set(_keys(_without_lab_pair_counts(name, json.loads((WEB_DATA / name).read_text()))))
        assert not keys & FORBIDDEN_KEYS, (name, keys & FORBIDDEN_KEYS)
    clusters = json.loads((WEB_DATA / "clusters.json").read_text())
    assert all(g["n"] >= 5 for g in clusters["grid"])
    # Parity, scenario and sensitivity inputs are synthetic: none equals a training record's continuous
    # values (the dataset rounds glucose to whole numbers and BMI to 2 decimals; these inputs do not).
    parity = json.loads((WEB_DATA / "parity.json").read_text())
    assert sum(float(c["input"]["blood_glucose_level"]).is_integer() for c in parity[:190]) == 0


def test_repository_tracks_no_dataset_or_cached_training_arrays():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    assert tracked, "git ls-files returned nothing"
    for path in tracked:
        assert not path.startswith("data/"), path
        assert not path.endswith((".csv", ".pkl", ".npy", ".npz", ".joblib", ".parquet")), path
        assert not path.endswith("folds.json"), path


def test_experiment_results_hold_aggregates_only():
    for p in (ROOT / "experiments" / "2026-12-optimisation" / "results").glob("*.json"):
        text = p.read_text()
        # No list of more than 200 consecutive integers (an index list or row identifiers).
        assert not re.search(r"\[(\s*\d+\s*,){200}", text), p.name
