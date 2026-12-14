"""The four reported prediction scenarios and their neighbouring threshold values.

tests/fixtures/model_scenarios.json (written by scripts/build_fixtures.py) records scikit-learn's exact
outputs for the three published models and for the depth-7 forest on which the scenarios were originally
reported (rf_depth7, no longer published). The dataset-free tests check that the published exports
reproduce the recorded outputs, and that the published forest's thresholds and step behaviour are the
recorded ones. The original-dataset tests retrain the models and check scikit-learn itself, including the
historical forest and the README's audit figures, which describe that historical forest.
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.data import FEATURES, encode_patient
from analysis.exported import predict_gam
from scripts.export_web import rf_predict_from_json
from tests.conftest import WEB_DATA, lr_predict_from_json

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "model_scenarios.json").read_text())
CASES = FIXTURE["cases"]
# Enforced tolerances for these scenario cases (absolute predicted-probability differences). Exported leaf
# values carry 8 decimals, so the exported forest can differ slightly from scikit-learn; the logistic
# regression (against scikit-learn) and the GAM (against its Python reference implementation, MonoRampGAM in
# analysis/gam.py) differ only by float rounding. The 198 published parity cases use an absolute
# predicted-probability difference bound of 1e-6.
RF_TOLERANCE = 1e-9
LR_TOLERANCE = 1e-12
GAM_TOLERANCE = 1e-12
GLUCOSE, HBA1C = FEATURES.index("blood_glucose_level"), FEATURES.index("HbA1c_level")


def _load(name):
    return json.loads((WEB_DATA / name).read_text())


def _id(case):
    i = case["input"]
    return f"HbA1c {i['HbA1c_level']} glucose {i['blood_glucose_level']}"


def _case(hba1c, glucose):
    return next(c for c in CASES if (c["input"]["HbA1c_level"], c["input"]["blood_glucose_level"]) == (hba1c, glucose))


def test_fixture_covers_the_reported_scenarios():
    assert FIXTURE["features"] == FEATURES
    reported = {(c["input"]["HbA1c_level"], c["input"]["blood_glucose_level"]) for c in CASES if "reported" in c}
    assert reported == {(6.0, 210), (6.0, 211), (6.7, 210), (6.8, 210)}
    assert len(CASES) == 12
    for c in CASES:
        # The page's default smoking option is "No info": the all-zero smoking baseline.
        assert c["input"]["smoking_history"] == "No Info"
        assert (c["input"]["gender"], c["input"]["age"], c["input"]["bmi"]) == ("Female", 52, 33.3)
        assert {"lr", "rf", "gam", "rf_depth7"} <= set(c)


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_encoding_matches_the_recorded_feature_vector(case):
    assert encode_patient(case["input"]).iloc[0].tolist() == case["features"]


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_published_exports_reproduce_scikit_learn(case):
    x = np.array(case["features"])
    assert abs(rf_predict_from_json(_load("model_rf.json"), x) - case["rf"]) < RF_TOLERANCE
    assert abs(lr_predict_from_json(_load("model_lr.json"), x[None, :])[0] - case["lr"]) < LR_TOLERANCE
    assert abs(predict_gam(_load("model_gam.json"), x)[0] - case["gam"]) < GAM_TOLERANCE


def _shown(p):  # the page's format when the scenarios were reported: one decimal below 10%, whole percent above
    return f"{p * 100:.1f}%" if p < 0.1 else f"{p * 100:.0f}%"


def test_reported_percentages_match_the_recorded_outputs():
    # The scenarios were reported on the historical depth-7 forest and the (unchanged) logistic regression.
    for c in (c for c in CASES if "reported" in c):
        assert (_shown(c["rf_depth7"]), _shown(c["lr"])) == (c["reported"]["rf"], c["reported"]["lr"]), _id(c)


def test_published_forest_steps_at_the_shared_thresholds():
    # Flat on each side of each threshold, then one step to 100%: the optimised forest's recorded behaviour.
    below = [_case(6.0, g)["rf"] for g in (209, 209.99, 210)]
    above = [_case(6.0, g)["rf"] for g in (210.01, 211, 219, 220)]
    assert max(below) - min(below) < 1e-12 and max(above) - min(above) < 1e-12
    assert above[0] - below[0] > 0.9 and above[0] == 1.0
    assert abs(_case(6.6999, 210)["rf"] - _case(6.7, 210)["rf"]) < 1e-12
    assert abs(_case(6.6, 210)["rf"] - _case(6.7, 210)["rf"]) < 1e-12
    assert _case(6.7001, 210)["rf"] - _case(6.7, 210)["rf"] > 0.9
    assert _case(6.8, 210)["rf"] == 1.0
    # The historical forest had the same thresholds with smaller steps.
    assert _case(6.0, 211)["rf_depth7"] - _case(6.0, 210)["rf_depth7"] > 0.7
    # Logistic regression changes smoothly over the same steps.
    assert _case(6.0, 211)["lr"] - _case(6.0, 210)["lr"] < 0.01
    assert _case(6.8, 210)["lr"] - _case(6.7, 210)["lr"] < 0.06


def test_gam_rises_monotonically_through_the_scenarios():
    glucose = [_case(6.0, g)["gam"] for g in (209, 209.99, 210, 210.01, 211, 219, 220)]
    hba1c = [_case(h, 210)["gam"] for h in (6.6, 6.6999, 6.7, 6.7001, 6.8)]
    assert np.all(np.diff(glucose) > 0) and np.all(np.diff(hba1c) > 0)
    # Its largest change in these cases is between HbA1c 6.6 and 6.7: inside a gap with no records.
    assert hba1c[1] - hba1c[0] > 0.3


def _leaves(model, x):
    x32 = np.asarray(x, dtype=np.float32).astype(np.float64)
    out = []
    for tr in model["trees"]:
        n = 0
        while tr["f"][n] != -1:
            n = tr["l"][n] if x32[tr["f"][n]] <= tr["t"][n] else tr["r"][n]
        out.append(n)
    return out


def test_published_forest_thresholds_are_the_recorded_ones():
    model, facts = _load("model_rf.json"), FIXTURE["rf_facts"]
    assert len(model["trees"]) == facts["trees"] == 150
    glucose = sorted({t for tr in model["trees"] for f, t in zip(tr["f"], tr["t"]) if f == GLUCOSE and 195 <= t <= 225})
    hba1c = sorted({t for tr in model["trees"] for f, t in zip(tr["f"], tr["t"]) if f == HBA1C and 6.5 <= t <= 7.0})
    assert glucose == facts["glucose_thresholds_195_to_225"] == [210.0]
    assert hba1c == facts["hba1c_thresholds_6.5_to_7.0"]
    for tr in model["trees"]:
        splits = set(zip(tr["f"], tr["t"]))
        assert (GLUCOSE, 210.0) in splits
        assert any(f == HBA1C and abs(t - 6.7) < 1e-6 for f, t in splits)


def test_number_of_trees_that_change_at_each_threshold():
    model, facts = _load("model_rf.json"), FIXTURE["rf_facts"]["trees_changing_leaf"]

    def changed(a, b):
        return sum(x != y for x, y in zip(_leaves(model, _case(*a)["features"]), _leaves(model, _case(*b)["features"])))

    assert changed((6.0, 210), (6.0, 211)) == facts["HbA1c 6.0, glucose 210 -> 211"] == 150
    assert changed((6.7, 210), (6.8, 210)) == facts["HbA1c 6.7 -> 6.8, glucose 210"] == 150


def test_historical_forest_facts_are_recorded():
    h = FIXTURE["rf_depth7_facts"]
    assert h["trees_changing_leaf"] == {"HbA1c 6.0, glucose 210 -> 211": 128, "HbA1c 6.7 -> 6.8, glucose 210": 132}
    assert h["glucose_thresholds_195_to_225"] == [200.0, 210.0, 220.0]
    assert h["trees_splitting_at"] == {"glucose_210": 150, "hba1c_6.7": 150}


# ---------- original dataset ----------

@pytest.fixture(scope="module")
def trained(real_dataset):
    from analysis.data import load_dataset
    from analysis.models import fit_forest, make_historical_rf, train_models

    ds = load_dataset(real_dataset)
    res = train_models(ds, include_gam=True, lr_export=_load("model_lr.json"))
    return ds, res, fit_forest(make_historical_rf(), res.X_train, res.y_train)


def test_scikit_learn_reproduces_the_fixture(trained):
    _, res, old = trained
    X = pd.DataFrame([c["features"] for c in CASES], columns=FEATURES)
    for key, model in (("rf", res.rf), ("lr", res.lr), ("gam", res.gam), ("rf_depth7", old)):
        np.testing.assert_allclose(model.predict_proba(X)[:, 1], [c[key] for c in CASES], rtol=0, atol=1e-12, err_msg=key)


def test_historical_forest_leaf_changes(trained):
    _, _, old = trained
    at = lambda h, g: old.apply(pd.DataFrame([_case(h, g)["features"]], columns=FEATURES))[0]
    assert int((at(6.0, 210) != at(6.0, 211)).sum()) == 128
    assert int((at(6.7, 210) != at(6.8, 210)).sum()) == 132


def test_readme_audit_figures(trained):
    """The aggregate figures quoted in the README's "Model behaviour and dataset audit" section. They
    describe the forest published at the time (the historical depth-7 forest)."""
    from scripts.audit_model_behaviour import audit

    ds, res, old = trained
    a = audit(ds, replace(res, rf=old))
    assert a["records"] == 96128
    assert len(a["glucose_values"]) == 18 and len(a["hba1c_values"]) == 18
    assert a["records_glucose_between_200_and_220"] == 0 and a["records_hba1c_between_6.6_and_6.8"] == 0
    assert a["glucose_at_least_220"] == [3264, 3264]
    assert a["hba1c_at_least_6.8"] == [3888, 3888]
    assert a["either_rule"] == [5671, 5671]
    assert a["below_floor"] == [0, 52106]
    assert a["middle"] == [2811, 38351]
    assert a["rule_confusion_test"] == [[17530, 0], [543, 1153]]
    assert a["rf_matches_rule_on_test"] == a["test_records"] == 19226
    assert a["rule_auc_test"] == 0.8399
    assert (a["rf_auc_outside_rule"], a["lr_auc_outside_rule"]) == (0.8847, 0.8879)
    assert (a["rf_brier"], a["lr_brier"], a["base_rate_brier"]) == (0.0252, 0.0333, 0.0804)
    assert (a["rf_log_loss"], a["lr_log_loss"], a["base_rate_log_loss"]) == (0.1039, 0.1186, 0.2984)
    assert a["rf_inside_rule_mean_min"] == [0.9173, 0.8146]
    assert a["lr_inside_rule_mean_min"] == [0.8338, 0.0057]
    assert (a["rf_cv_auc"], a["lr_cv_auc"]) == ([0.9667, 0.0015], [0.962, 0.001])
