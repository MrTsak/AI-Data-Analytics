"""The monotone piecewise-linear GAM (analysis/gam.py) and its published export. No dataset needed."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis.config import load_config
from analysis.data import FEATURES, load_dataset
from analysis.exported import gam_logit, predict_gam
from analysis.gam import AGE_KNOTS, BMI_KNOTS, LINEAR, MonoRampGAM
from analysis.models import split
from tests.conftest import WEB_DATA, assert_parity

GLUCOSE, HBA1C = "blood_glucose_level", "HbA1c_level"


@pytest.fixture(scope="module")
def published():
    return json.loads((WEB_DATA / "model_gam.json").read_text())


@pytest.fixture(scope="module")
def synthetic_fit(synthetic_csv):
    ds = load_dataset(synthetic_csv)
    X_raw, X_test, y, _, fill = split(ds)
    return MonoRampGAM(1e-5).fit(X_raw.fillna(fill), y), X_raw.fillna(fill), X_test.fillna(fill)


def test_published_export_structure(published):
    cfg = load_config()["models"]["gam"]["structure"]
    assert published["type"] == "ramp-gam" and published["features"] == FEATURES
    assert [t["feature"] for t in published["terms"]] == [GLUCOSE, HBA1C, "age", "bmi"]
    knots = {t["feature"]: t["knots"] for t in published["terms"]}
    assert knots[GLUCOSE] == cfg["lab_knots_expected"][GLUCOSE]
    assert knots[HBA1C] == cfg["lab_knots_expected"][HBA1C]
    assert knots["age"] == AGE_KNOTS == cfg["age_knots"] and knots["bmi"] == BMI_KNOTS == cfg["bmi_knots"]
    for t in published["terms"]:
        assert len(t["coef"]) == len(t["knots"]) - 1
        assert t["clip"] == [t["knots"][0], t["knots"][-1]]
        assert t["knots"] == sorted(set(t["knots"]))
    assert list(published["linear"]) == LINEAR
    assert all(np.isfinite(v) for t in published["terms"] for v in t["coef"])


def test_published_gam_is_monotone_by_construction(published):
    for t in published["terms"]:
        if t["feature"] in (GLUCOSE, HBA1C):
            assert min(t["coef"]) >= 0, t["feature"]


def test_published_gam_never_decreases_on_dense_lab_grids(published):
    rng = np.random.default_rng(0)
    bases = rng.uniform(0, 1, (200, len(FEATURES)))
    bases[:, FEATURES.index("age")] *= 80
    bases[:, FEATURES.index("bmi")] = 10 + 86 * bases[:, FEATURES.index("bmi")]
    for f, grid in ((GLUCOSE, np.linspace(60, 320, 521)), (HBA1C, np.linspace(3.0, 9.5, 651))):
        for base in bases:
            Z = np.tile(base, (len(grid), 1))
            Z[:, FEATURES.index(f)] = grid
            z = gam_logit(published, Z)
            assert np.min(np.diff(z)) >= -1e-12, f


def test_gam_is_linear_between_recorded_values_and_flat_outside(published):
    base = np.zeros(len(FEATURES))
    base[FEATURES.index("age")], base[FEATURES.index("bmi")] = 42, 27.3
    g = FEATURES.index(GLUCOSE)
    knots = next(t["knots"] for t in published["terms"] if t["feature"] == GLUCOSE)
    for lo, hi in zip(knots[:-1], knots[1:]):
        xs = np.linspace(lo, hi, 7)
        Z = np.tile(base, (7, 1))
        Z[:, g] = xs
        z = gam_logit(published, Z)
        assert np.allclose(np.diff(z, 2), 0, atol=1e-12), (lo, hi)
    Z = np.tile(base, (3, 1))
    Z[:, g] = [knots[-1], knots[-1] + 50, 1e6]
    assert np.ptp(gam_logit(published, Z)) == 0
    Z[:, g] = [knots[0], knots[0] - 50, -1e6]
    assert np.ptp(gam_logit(published, Z)) == 0


def test_knots_come_from_the_rows_passed_to_fit(synthetic_fit):
    gam, X_train, _ = synthetic_fit
    for f in (GLUCOSE, HBA1C):
        assert gam.knots_[f] == sorted(X_train[f].unique().tolist())
    # Fitting on a subset changes the knots to that subset's values.
    sub = X_train[X_train[GLUCOSE] < 200]
    gam2 = MonoRampGAM(1e-5).fit(sub, np.r_[np.zeros(len(sub) - 50), np.ones(50)])
    assert max(gam2.knots_[GLUCOSE]) < 200


def test_synthetic_fit_converges_is_monotone_and_exports_exactly(synthetic_fit):
    gam, _, X_test = synthetic_fit
    assert gam.converged_
    ex = gam.export()
    for t in ex["terms"][:2]:
        assert min(t["coef"]) >= 0
    assert_parity(predict_gam(ex, X_test.to_numpy()), gam.predict_proba(X_test)[:, 1], tolerance=1e-12)
    # The export is plain JSON and round-trips without loss.
    assert json.loads(json.dumps(ex)) == ex
    assert np.array_equal(predict_gam(json.loads(json.dumps(ex)), X_test.to_numpy()), predict_gam(ex, X_test.to_numpy()))


def test_gam_is_deterministic(synthetic_csv):
    ds = load_dataset(synthetic_csv)
    X_raw, _, y, _, fill = split(ds)
    a = MonoRampGAM(1e-5).fit(X_raw.fillna(fill), y).export()
    b = MonoRampGAM(1e-5).fit(X_raw.fillna(fill), y).export()
    assert json.dumps(a) == json.dumps(b)


def test_glucose_knots_are_exported_as_whole_numbers(published):
    text = (WEB_DATA / "model_gam.json").read_text()
    assert '"knots":[80,85,90,100,126,' in text and '"knots":[3.5,4.0,4.5,' in text


def test_predict_accepts_frames_and_arrays(synthetic_fit):
    gam, _, X_test = synthetic_fit
    assert np.array_equal(gam.predict_proba(X_test), gam.predict_proba(X_test.to_numpy()))
    assert set(np.unique(gam.predict(pd.DataFrame(X_test)))) <= {0, 1}
