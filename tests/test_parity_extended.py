"""Exports against the reference predictions on 3,277 synthetic inputs (tests/fixtures/parity_extended.json).

The expected values were recorded by scripts/build_fixtures.py: scikit-learn predict_proba for Logistic
Regression and Random Forest, and the Python reference implementation (MonoRampGAM in analysis/gam.py) for
the GAM. (The fixture's own "about" text calls all three "scikit-learn outputs".) The published JSON
models are evaluated with the reference evaluators in analysis/exported.py, which mirror the browser.
tests/js/parity-extended.test.mjs runs the same inputs through the JavaScript evaluators.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from analysis.data import FEATURES
from analysis.exported import predict_gam, predict_lr, predict_rf, predict_rf_one
from tests.conftest import WEB_DATA, assert_parity

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "parity_extended.json").read_text())
X = np.array(FIXTURE["x"])
# The extended parity cases use model-specific absolute predicted-probability tolerances of 1e-12 for
# Logistic Regression and GAM, and 1e-8 for Random Forest (leaf values are exported with 8 decimals).
TOLERANCE = {"lr": 1e-12, "rf": 1e-8, "gam": 1e-12}


def _model(key):
    return json.loads((WEB_DATA / f"model_{key}.json").read_text())


def test_fixture_shape_and_inputs():
    assert FIXTURE["features"] == FEATURES and X.shape == (3277, len(FEATURES))
    a, b = X[3000:3221], X[3221:]
    g, h = FEATURES.index("blood_glucose_level"), FEATURES.index("HbA1c_level")
    assert np.array_equal(a[:, g], np.arange(80, 301.0)) and np.ptp(np.delete(a, g, axis=1), axis=0).max() == 0
    assert np.allclose(b[:, h], np.round(np.arange(3.5, 9.0001, 0.1), 1)) and np.ptp(np.delete(b, h, axis=1), axis=0).max() == 0
    smoking = X[:, [FEATURES.index(f) for f in FEATURES if f.startswith("smoking_")]]
    assert set(smoking.sum(axis=1)) <= {0.0, 1.0}


@pytest.mark.parametrize("key, predict", [("lr", predict_lr), ("rf", predict_rf), ("gam", predict_gam)])
def test_published_exports_reproduce_scikit_learn(key, predict):
    assert_parity(predict(_model(key), X), FIXTURE[key], tolerance=TOLERANCE[key])


def test_vectorised_and_single_row_forest_walkers_agree():
    rf = _model("rf")
    assert np.array_equal(predict_rf(rf, X[:300]), [predict_rf_one(rf, x) for x in X[:300]])


def test_gam_is_monotone_on_the_scenario_sweeps():
    assert np.all(np.diff(FIXTURE["gam"][3000:3221]) >= -1e-15)
    assert np.all(np.diff(FIXTURE["gam"][3221:]) >= -1e-15)


def test_estimates_are_not_capped_smoothed_or_averaged():
    # Every model can reach both ends of the scale; nothing clamps them.
    for key in ("lr", "rf", "gam"):
        p = np.array(FIXTURE[key])
        assert p.min() < 0.001 and p.max() > 0.999, key
        assert ((p >= 0) & (p <= 1)).all()
    # The forest's jump at glucose 210 -> 211 stays a single large step in Scenario A.
    rf = np.array(FIXTURE["rf"][3000:3221]) * 100
    assert np.max(np.diff(rf)) > 90 and np.argmax(np.diff(rf)) == 130
