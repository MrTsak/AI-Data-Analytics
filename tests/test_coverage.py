"""Coverage metadata (analysis/coverage.py, web/data/coverage.json). No dataset needed."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis.config import load_config
from analysis.coverage import (LAB, assess, build_coverage, cell_counts, cell_index, lab_rules, sharp_change,
                               two_proportion_p)
from analysis.data import FEATURES, encode_patient, load_dataset
from analysis.models import split
from tests.conftest import WEB_DATA

RULES = load_config()["coverage"]
GLUCOSE, HBA1C = "blood_glucose_level", "HbA1c_level"


@pytest.fixture(scope="module")
def cov():
    return json.loads((WEB_DATA / "coverage.json").read_text())


def _table(rows):
    """Synthetic per-value table [(value, positives, records)] -> x and y arrays."""
    x, y = [], []
    for v, k, n in rows:
        x += [v] * n
        y += [1] * k + [0] * (n - k)
    return pd.Series(x, dtype=float), np.array(y)


# ---------- the rule, on constructed tables ----------

def test_sharp_changes_need_minimum_support():
    # 0 of 3 against 2 of 3: the prototype would flag it; the minimum-support rule does not.
    assert sharp_change((0, 3), (2, 3), RULES, min_support=False, significance=False)
    assert not sharp_change((0, 3), (2, 3), RULES)
    assert sharp_change((0, 500), (100, 500), RULES)


def test_sharp_changes_need_significance():
    # 0 of 100 against 6 of 100 passes the size condition but not p < 0.001.
    assert two_proportion_p(0, 100, 6, 100) > RULES["transition_alpha"]
    assert not sharp_change((0, 100), (6, 100), RULES)
    assert sharp_change((0, 1000), (60, 1000), RULES)


def test_small_differences_are_not_transitions():
    assert not sharp_change((800, 10000), (900, 10000), RULES)  # 8% against 9%, significant but small
    assert two_proportion_p(0, 10, 0, 10) == 1.0 and two_proportion_p(10, 10, 10, 10) == 1.0


def test_isolated_value_rule():
    x, y = _table([(1, 80, 1000), (2, 0, 1000), (3, 85, 1000), (4, 85, 1000), (5, 1000, 1000)])
    r = lab_rules(x, y, RULES)
    assert r["isolated_values"] == [2.0]
    status = {(g["lo"], g["hi"]): g["status"] for g in r["gaps"]}
    assert status == {(1, 2): "beside isolated value", (2, 3): "beside isolated value",
                      (3, 4): "between", (4, 5): "transition"}
    # Without the isolation condition both sides of the isolated value would be transitions.
    r = lab_rules(x, y, RULES, isolation=False)
    assert [g["status"] for g in r["gaps"]][:2] == ["transition", "transition"]


def test_sparse_values_are_reported_and_never_create_transitions():
    x, y = _table([(1, 0, 1000), (2, 3, 5), (3, 0, 1000)])
    r = lab_rules(x, y, RULES)
    assert r["sparse_values"] == [2.0]
    assert all(g["status"] == "between" for g in r["gaps"])


def test_cell_index_layout_is_fixed():
    layout = {k: RULES[k] for k in ("age_bands", "bmi_bands", "glucose_regimes", "hba1c_regimes")}
    seen = {cell_index(layout, a, b, g, h, ht, hd)
            for a in (5, 15, 25, 35, 45, 55, 65, 75) for b in (15, 20, 27, 32, 37, 50)
            for g in (90, 150, 250) for h in (5, 6, 7) for ht in (0, 1) for hd in (0, 1)}
    assert seen == set(range(8 * 6 * 3 * 3 * 2 * 2))
    # Band edges belong to the upper band; age 80 is in the last band.
    assert cell_index(layout, 80, 27, 125.9, 5.69, 0, 0) != cell_index(layout, 80, 27, 126, 5.69, 0, 0)
    assert cell_index(layout, 80, 27, 90, 5, 0, 0) == cell_index(layout, 79, 27, 90, 5, 0, 0)


# ---------- the published metadata ----------

def test_published_lab_statuses(cov):
    g, h = cov["lab"][GLUCOSE], cov["lab"][HBA1C]
    assert len(g["values"]) == len(h["values"]) == 18
    trans = lambda lab: [(x["lo"], x["hi"]) for x in lab["gaps"] if x["status"] == "transition"]
    assert trans(g) == [(100.0, 126.0), (200.0, 220.0)]
    assert trans(h) == [(5.0, 5.7), (6.6, 6.8)]
    assert g["isolated_values"] == [158.0] and h["isolated_values"] == []
    assert [x["status"] for x in g["gaps"] if 155 <= x["lo"] < 159] == ["beside isolated value"] * 2
    assert g["sparse_values"] == [] and h["sparse_values"] == []
    assert cov["source"] == "training partition only" and cov["schema"] == "coverage-v1"


def test_assess_distinguishes_every_status(cov):
    def at(**kw):
        p = dict(gender="Female", age=42, bmi=27.3, hypertension=0, heart_disease=0, smoking_history="No Info",
                 HbA1c_level=5.7, blood_glucose_level=140)
        p.update(kw)
        return assess(cov, encode_patient(p).iloc[0].to_numpy(float))

    assert at()[GLUCOSE]["status"] == "observed" and at()[HBA1C]["status"] == "observed"
    assert at(blood_glucose_level=138)[GLUCOSE] == {"status": "between", "lo": 130.0, "hi": 140.0}
    assert at(blood_glucose_level=210)[GLUCOSE]["status"] == "transition"
    assert at(blood_glucose_level=156)[GLUCOSE]["status"] == "beside isolated value"
    assert at(blood_glucose_level=158)[GLUCOSE] == {"status": "observed", "isolated": True}
    assert at(HbA1c_level=5.5)[HBA1C]["status"] == "transition"
    assert at(HbA1c_level=6.7)[HBA1C]["status"] == "transition"
    assert at(bmi=11.0)["bmi"] == "sparse" and at(bmi=10.1)["bmi"] == "unsupported" and at(bmi=70)["bmi"] == "unsupported"
    assert at()["age"] == "supported" and at()["combination"] == "well represented"
    assert at(age=6, bmi=17, blood_glucose_level=280, HbA1c_level=5.8)["combination"] == "poorly represented"


def test_published_metadata_holds_no_counts_or_records(cov):
    text = json.dumps(cov)
    for word in ('"n"', '"count"', '"records"', '"rate"', '"positives"'):
        assert word not in text
    assert set(cov) == {"schema", "source", "rules", "lab", "dense", "combinations"}
    assert set(cov["combinations"]) == {"layout", "cells", "well_represented"}
    ids = cov["combinations"]["well_represented"]
    assert ids == sorted(set(ids)) and all(0 <= i < cov["combinations"]["cells"] for i in ids)
    for f in ("age", "bmi"):
        assert all(set(r) == {"lo", "hi", "status"} and r["status"] in ("sparse", "unsupported") for r in cov["dense"][f]["runs"])
    for f in LAB:
        assert set(cov["lab"][f]) == {"values", "sparse_values", "isolated_values", "gaps"}
    assert cov["rules"]["k_anonymity"] >= 20


# ---------- the export, rebuilt on synthetic data ----------

def test_build_coverage_matches_its_definitions_on_synthetic_data(synthetic_csv):
    ds = load_dataset(synthetic_csv)
    X_raw, _, y, _, fill = split(ds)
    X = X_raw.fillna(fill)
    form = {f: {"min": float(X[f].min()), "max": float(X[f].max())} for f in ("age", "bmi")}
    cov = build_coverage(X, y, RULES, form)
    counts = cell_counts(X, cov["combinations"]["layout"])
    assert cov["combinations"]["well_represented"] == sorted(int(i) for i in counts[counts >= RULES["k_anonymity"]].index)
    for f in LAB:
        assert cov["lab"][f]["values"] == sorted(X[f].unique().tolist())
    # Every grid value's status equals a direct count of training records in its window.
    s = np.sort(X["bmi"].to_numpy())
    for x in np.round(np.arange(round(form["bmi"]["min"], 1), form["bmi"]["max"], 0.1), 1)[::7]:
        n = int(((s >= x - 0.5 - 1e-9) & (s <= x + 0.5 + 1e-9)).sum())
        want = "supported" if n >= RULES["min_support"] else "sparse" if n >= RULES["k_anonymity"] else "unsupported"
        got = assess(cov, np.r_[0, 40, 0, 0, x, 5.0, 100, [0] * 5])["bmi"]
        assert got == want, x
    assert FEATURES.index("bmi") == 4


def test_coverage_cases_fixture_is_current():
    """The JavaScript coverage port is tested against this fixture; it must match the reference evaluator."""
    import json
    from pathlib import Path
    from scripts.build_coverage_cases import OUT, build
    assert json.loads(Path(OUT).read_text()) == json.loads(json.dumps(build()))
