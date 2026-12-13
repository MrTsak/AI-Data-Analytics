import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "sample.csv"
WEB_DATA = ROOT / "web" / "data"

# REQUIRE_DATASET=1: fail, instead of skipping, when the original dataset is missing.
REQUIRE_DATASET = os.environ.get("REQUIRE_DATASET") == "1"
# REQUIRE_DESKTOP=1: fail, instead of skipping, when Tkinter or a display is missing, and fail
# the run unless every synthetic desktop test has run and passed.
REQUIRE_DESKTOP = os.environ.get("REQUIRE_DESKTOP") == "1"
# REQUIRE_SYNTHETIC=1 (set in continuous integration): fail the run unless every collected test
# that does not need the original dataset has run and passed. Original-dataset tests, skipped
# because data/sample.csv is missing, are then the only permitted skips.
REQUIRE_SYNTHETIC = os.environ.get("REQUIRE_SYNTHETIC") == "1"

DATASET_SKIP_REASON = ("original dataset not found at data/sample.csv; it is not distributed with "
                       "this repository (see the README's Dataset and attribution section)")
# The 198 published parity cases use an absolute predicted-probability difference bound of 1e-6.
PARITY_TOLERANCE = 1e-6


def pytest_configure(config):
    config.addinivalue_line("markers", "desktop: desktop application tests (need Tkinter and a display)")
    config.addinivalue_line("markers", "original_dataset: tests that need the original dataset at data/sample.csv")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "real_dataset" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.original_dataset)
    config._synthetic_desktop_tests = {
        item.nodeid for item in items
        if item.get_closest_marker("desktop") and "[synthetic]" in item.nodeid}


def pytest_collection_finish(session):
    # session.items is the final list, after any -k or -m deselection.
    session.config._required_tests = {
        item.nodeid for item in session.items if not item.get_closest_marker("original_dataset")}


def _passed(stats) -> set:
    return {r.nodeid for r in stats.get("passed", []) if getattr(r, "when", "call") == "call"}


def _fail_run(session, reporter, message):
    if reporter:
        reporter.write_line("")  # start on a new line after the progress output
        reporter.write_line(message, red=True)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_sessionfinish(session, exitstatus):
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    stats = reporter.stats if reporter else {}
    passed = _passed(stats)
    if REQUIRE_DESKTOP:
        expected = getattr(session.config, "_synthetic_desktop_tests", set())
        missing = sorted(expected - passed)
        if not expected or missing:
            detail = "no synthetic desktop tests were collected" if not expected else \
                f"these synthetic desktop tests did not pass: {', '.join(missing)}"
            _fail_run(session, reporter, f"REQUIRE_DESKTOP=1: {detail}")
    if REQUIRE_SYNTHETIC:
        required = getattr(session.config, "_required_tests", set())
        missing = sorted(required - passed)
        # A skipped module or class never reaches session.items, so check collection skips too.
        skipped = stats.get("skipped", [])
        collect_skips = sorted(r.nodeid for r in skipped if isinstance(r, pytest.CollectReport))
        # Only original-dataset tests may skip, and only because the dataset is missing.
        other_skips = sorted(r.nodeid for r in skipped if isinstance(r, pytest.TestReport)
                             and DATASET_SKIP_REASON not in str(r.longrepr))
        problems = []
        if not required:
            problems.append("no dataset-independent tests were collected")
        if missing:
            problems.append(f"these dataset-independent tests did not pass: {', '.join(missing)}")
        if collect_skips:
            problems.append(f"these modules were skipped: {', '.join(collect_skips)}")
        if other_skips:
            problems.append(f"these tests were skipped for a reason other than the missing dataset: "
                            f"{', '.join(other_skips)}")
        if problems:
            _fail_run(session, reporter, "REQUIRE_SYNTHETIC=1: " + "; ".join(problems))


@pytest.fixture(scope="session")
def real_dataset():
    """The original dataset's path. Skips (or fails with REQUIRE_DATASET=1) when it is missing."""
    if DATA.exists():
        return DATA
    if REQUIRE_DATASET:
        pytest.fail(f"REQUIRE_DATASET=1 but the {DATASET_SKIP_REASON}", pytrace=False)
    pytest.skip(DATASET_SKIP_REASON)


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory):
    """Deterministic SYNTHETIC dataset (tests/synthetic.py), written to a temporary directory."""
    from tests.synthetic import make_synthetic

    path = tmp_path_factory.mktemp("synthetic") / "SYNTHETIC_diabetes.csv"
    assert ROOT not in path.parents, "synthetic data must be written outside the repository"
    make_synthetic().to_csv(path, index=False)
    return path


def _protected_files() -> dict:
    """Hashes of every file in data/ and web/data/: the dataset and the published exports."""
    files = {}
    for folder in (ROOT / "data", WEB_DATA):
        if folder.exists():
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    files[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return files


@pytest.fixture(scope="session", autouse=True)
def protected_files_unchanged():
    """Fail the run if any test creates, changes or deletes a file in data/ or web/data/."""
    before = _protected_files()
    yield
    after = _protected_files()
    assert after == before, "tests must not create, change or delete files in data/ or web/data/"


def assert_parity(got, want, tolerance=PARITY_TOLERANCE):
    """Assert that every absolute difference is strictly smaller than `tolerance`.

    No relative tolerance is applied (unlike np.allclose's default rtol), and NaN fails.
    """
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert got.shape == want.shape, f"shape {got.shape} != {want.shape}"
    assert got.size, "no values to compare"
    worst = float(np.max(np.abs(got - want)))
    assert worst < tolerance, f"largest absolute difference {worst!r} is not smaller than {tolerance!r}"


def lr_predict_from_json(model: dict, X) -> np.ndarray:
    """Logistic Regression probability from an exported model_lr.json (as web/js/models.js does)."""
    X = np.asarray(X, dtype=float)
    z = ((X - np.array(model["mean"])) / np.array(model["scale"])) @ np.array(model["coef"]) + model["intercept"]
    return 1 / (1 + np.exp(-z))
