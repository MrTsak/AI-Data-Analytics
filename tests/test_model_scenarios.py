"""The four reported prediction scenarios and their neighbouring threshold values.

tests/fixtures/model_scenarios.json records scikit-learn's exact outputs for the published models.
The dataset-free tests check that the published exports reproduce them, and that the decision-tree
thresholds behind the Random Forest's sharp changes are the ones the README describes. The
original-dataset test retrains the models and checks scikit-learn itself.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.data import FEATURES, encode_patient
from scripts.export_web import rf_predict_from_json
from tests.conftest import WEB_DATA, lr_predict_from_json

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "model_scenarios.json").read_text())
CASES = FIXTURE["cases"]
# Exported leaf values carry 8 decimals, so the forest's average can differ from scikit-learn by
# about 1e-10; the logistic regression differs only by float rounding. Both are far inside the
# README's 0.000001 parity rule.
RF_TOLERANCE = 1e-9
LR_TOLERANCE = 1e-12
GLUCOSE, HBA1C = FEATURES.index("blood_glucose_level"), FEATURES.index("HbA1c_level")


def _load(name):
    return json.loads((WEB_DATA / name).read_text())


def _id(case):
    i = case["input"]
    return f"HbA1c {i['HbA1c_level']} glucose {i['blood_glucose_level']}"


def test_fixture_covers_the_reported_scenarios():
    assert FIXTURE["features"] == FEATURES
    reported = {(c["input"]["HbA1c_level"], c["input"]["blood_glucose_level"]) for c in CASES if "reported" in c}
    assert reported == {(6.0, 210), (6.0, 211), (6.7, 210), (6.8, 210)}
    for c in CASES:
        # The page's default smoking option is "No info": the all-zero smoking baseline.
        assert c["input"]["smoking_history"] == "No Info"
        assert (c["input"]["gender"], c["input"]["age"], c["input"]["bmi"]) == ("Female", 52, 33.3)


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_encoding_matches_the_recorded_feature_vector(case):
    assert encode_patient(case["input"]).iloc[0].tolist() == case["features"]


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_published_exports_reproduce_scikit_learn(case):
    x = np.array(case["features"])
    assert abs(rf_predict_from_json(_load("model_rf.json"), x) - case["rf"]) < RF_TOLERANCE
    assert abs(lr_predict_from_json(_load("model_lr.json"), x[None, :])[0] - case["lr"]) < LR_TOLERANCE


def test_reported_percentages_match_the_recorded_outputs():
    def shown(p):  # the page's format when the scenarios were reported: one decimal below 10%, whole percent above
        return f"{p * 100:.1f}%" if p < 0.1 else f"{p * 100:.0f}%"

    for c in (c for c in CASES if "reported" in c):
        assert (shown(c["rf"]), shown(c["lr"])) == (c["reported"]["rf"], c["reported"]["lr"]), _id(c)


def _case(hba1c, glucose):
    return next(c for c in CASES if (c["input"]["HbA1c_level"], c["input"]["blood_glucose_level"]) == (hba1c, glucose))


def test_random_forest_steps_at_the_shared_thresholds():
    # Flat on each side of the threshold, then one large step: the behaviour the README documents.
    below = [_case(6.0, g)["rf"] for g in (209, 209.99, 210)]
    above = [_case(6.0, g)["rf"] for g in (210.01, 211, 219)]
    assert max(below) - min(below) < 1e-12 and max(above) - min(above) < 1e-12
    assert above[0] - below[0] > 0.7
    assert abs(_case(6.6999, 210)["rf"] - _case(6.7, 210)["rf"]) < 1e-12
    assert _case(6.7001, 210)["rf"] - _case(6.7, 210)["rf"] > 0.7
    assert _case(6.8, 210)["rf"] - _case(6.7, 210)["rf"] > 0.7
    # The logistic regression changes smoothly over the same steps.
    assert _case(6.0, 211)["lr"] - _case(6.0, 210)["lr"] < 0.01
    assert _case(6.8, 210)["lr"] - _case(6.7, 210)["lr"] < 0.06


def _leaves(model, x):
    x32 = np.asarray(x, dtype=np.float32).astype(np.float64)
    out = []
    for tr in model["trees"]:
        n = 0
        while tr["f"][n] != -1:
            n = tr["l"][n] if x32[tr["f"][n]] <= tr["t"][n] else tr["r"][n]
        out.append(n)
    return out


def test_every_tree_shares_the_glucose_and_hba1c_thresholds():
    model = _load("model_rf.json")
    assert len(model["trees"]) == 150
    for tr in model["trees"]:
        splits = set(zip(tr["f"], tr["t"]))
        assert (GLUCOSE, 210.0) in splits
        assert any(f == HBA1C and abs(t - 6.7) < 1e-6 for f, t in splits)
    # No published glucose threshold lies strictly between 210 and 220.
    assert not any(f == GLUCOSE and 210 < t < 220 for tr in model["trees"] for f, t in zip(tr["f"], tr["t"]))


def test_number_of_trees_that_change_at_each_threshold():
    model = _load("model_rf.json")

    def changed(a, b):
        return sum(x != y for x, y in zip(_leaves(model, _case(*a)["features"]), _leaves(model, _case(*b)["features"])))

    assert changed((6.0, 210), (6.0, 211)) == 128
    assert changed((6.7, 210), (6.8, 210)) == 132


@pytest.fixture(scope="module")
def trained(real_dataset):
    from analysis.data import load_dataset
    from analysis.models import train_models

    ds = load_dataset(real_dataset)
    return ds, train_models(ds)


def test_scikit_learn_reproduces_the_fixture(trained):
    _, res = trained
    X = pd.DataFrame([c["features"] for c in CASES], columns=FEATURES)
    np.testing.assert_allclose(res.rf.predict_proba(X)[:, 1], [c["rf"] for c in CASES], rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.lr.predict_proba(X)[:, 1], [c["lr"] for c in CASES], rtol=0, atol=1e-12)


def test_readme_audit_figures(trained):
    """The aggregate figures quoted in the README's "Model behaviour and dataset audit" section."""
    from scripts.audit_model_behaviour import audit

    a = audit(*trained)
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
