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


def test_published_metadata_holds_no_records_rates_or_cell_counts(cov):
    """Aggregates only. Record counts appear only for exact laboratory pairs (I5B); never an outcome count or rate."""
    text = json.dumps({k: v for k, v in cov.items() if k != "pairs"})
    for word in ('"n"', '"count"', '"counts"', '"records"', '"rate"', '"positives"'):
        assert word not in text
    assert set(cov) == {"schema", "source", "rules", "lab", "dense", "combinations", "pairs"}
    assert set(cov["pairs"]) == {"key", "small_count", "counts"} and cov["pairs"]["small_count"] == "<10"
    assert all((isinstance(n, int) and n >= 10) or n == "<10" for n in cov["pairs"]["counts"].values())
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


# ---------- I5B: exact laboratory pairs ----------

def test_canonical_value_is_exact_and_matches_javascript_strings():
    from analysis.coverage import canonical_value, pair_key
    assert [canonical_value(v) for v in (140.0, 140, 6.6, 7.0, 3.5, 158.0000000001, 6.65)] == \
        ["140", "140", "6.6", "7", "3.5", "158.0000000001", "6.65"]
    assert pair_key(6.6, 140.0) == "6.6|140"
    for bad in (float("nan"), float("inf"), 1e-7, 1e22):
        with pytest.raises(ValueError):
            canonical_value(bad)


def test_published_pairs_match_the_i3_findings(cov):
    from analysis.coverage import pair_key, pair_status
    hv, gv = cov["lab"][HBA1C]["values"], cov["lab"][GLUCOSE]["values"]
    counts = cov["pairs"]["counts"]
    assert len(counts) == 269 and len(hv) * len(gv) - len(counts) == 55
    assert sum(counts.values()) == 76902 and min(counts.values()) == 27
    assert list(counts) == [pair_key(h, g) for h in hv for g in gv if pair_key(h, g) in counts]
    assert pair_status(cov, 7.0, 90.0) == {"hba1c_recorded": True, "glucose_recorded": True, "recorded_together": False, "records": None}
    assert pair_status(cov, 7.0, 158.0)["recorded_together"] is False
    assert pair_status(cov, 6.7, 168.0) == {"hba1c_recorded": False, "glucose_recorded": False, "recorded_together": False, "records": None}
    assert pair_status(cov, 5.7, 140.0)["records"] == 489 and pair_status(cov, 7.0, 140.0)["records"] == 42
    # No snapping: values next to recorded ones are not recorded.
    assert pair_status(cov, 6.65, 140.0)["hba1c_recorded"] is False
    assert pair_status(cov, 6.6, 158.0000000001)["glucose_recorded"] is False


def test_pair_counts_on_synthetic_data(synthetic_csv):
    from analysis.coverage import pair_counts, pair_key
    ds = load_dataset(synthetic_csv)
    X_raw, _, y, _, fill = split(ds)
    X = X_raw.fillna(fill)
    got = pair_counts(X)
    direct = X.groupby([HBA1C, GLUCOSE]).size()
    for (h, g), n in direct.items():
        assert got[pair_key(h, g)] == (int(n) if n >= 10 else "<10")
    assert len(got) == len(direct)
    form = {f: {"min": float(X[f].min()), "max": float(X[f].max())} for f in ("age", "bmi")}
    assert build_coverage(X, y, RULES, form)["pairs"]["counts"] == got


# ---------- I5B correction U3: exact-value membership for the individual laboratory lookup ----------

FORMER_TOLERANCE = (1e-12, 1e-10, 5e-10, 9e-10, 9.9e-10)


def _recorded(cov, f, x):
    from analysis.coverage import lab_status
    return lab_status(cov, f, x)["status"] in ("observed", "sparse value")


def test_exactly_recorded_lab_values_are_recorded_in_both_lookups(cov):
    from analysis.coverage import pair_status
    for f, flag in ((HBA1C, "hba1c_recorded"), (GLUCOSE, "glucose_recorded")):
        for v in cov["lab"][f]["values"]:
            assert _recorded(cov, f, v), (f, v)
            ps = pair_status(cov, v, 140.0) if f == HBA1C else pair_status(cov, 5.7, v)
            assert ps[flag] is True, (f, v)


def test_ordinary_unrecorded_lab_values_lie_in_the_gap_between_neighbours(cov):
    from analysis.coverage import lab_status
    for f, x, lo, hi in ((GLUCOSE, 156.0, 155.0, 158.0), (GLUCOSE, 180.0, 160.0, 200.0), (GLUCOSE, 140.4, 140.0, 145.0),
                         (HBA1C, 6.65, 6.6, 6.8), (HBA1C, 5.75, 5.7, 5.8)):
        s = lab_status(cov, f, x)
        assert (s["lo"], s["hi"]) == (lo, hi) and not _recorded(cov, f, x), (f, x)


def test_values_beside_recorded_values_and_within_the_former_tolerance_are_not_recorded(cov):
    import math
    from analysis.coverage import lab_status, pair_status
    for f, flag in ((HBA1C, "hba1c_recorded"), (GLUCOSE, "glucose_recorded")):
        values = cov["lab"][f]["values"]
        for i, v in enumerate(values):
            near = [math.nextafter(v, -math.inf), math.nextafter(v, math.inf)] + [v + s * d for d in FORMER_TOLERANCE for s in (-1, 1)]
            for x in near:
                assert x != v
                s = lab_status(cov, f, x)
                assert not _recorded(cov, f, x), (f, v, x)
                if x < v:
                    assert s == {"status": "outside"} if i == 0 else (s["lo"], s["hi"]) == (values[i - 1], v), (f, v, x)
                else:
                    assert s == {"status": "outside"} if i == len(values) - 1 else (s["lo"], s["hi"]) == (v, values[i + 1]), (f, v, x)
                ps = pair_status(cov, x, 140.0) if f == HBA1C else pair_status(cov, 5.7, x)
                assert ps[flag] is False and ps["recorded_together"] is False, (f, v, x)
    assert lab_status(cov, GLUCOSE, 158.0000000001) == {"status": "beside isolated value", "lo": 158.0, "hi": 159.0}
    assert lab_status(cov, GLUCOSE, 158.0) == {"status": "observed", "isolated": True}


def test_individual_and_joint_lookups_agree_through_assess(cov):
    """assess() on encoded profiles: the individual statuses and the pair flags never disagree, including on
    every form value and on typed values beside recorded ones (inputs are never rounded)."""
    base = dict(gender="Female", age=42.0, bmi=26.5, hypertension=0, heart_disease=0, smoking_history="No Info",
                HbA1c_level=5.7, blood_glucose_level=140.0)
    profiles = [{**base, HBA1C: round(3.5 + i / 10, 1)} for i in range(56)]
    profiles += [{**base, GLUCOSE: float(g)} for g in range(80, 301)]
    profiles += [{**base, GLUCOSE: 158.0 + s * d} for d in FORMER_TOLERANCE for s in (-1, 1)]
    profiles += [{**base, HBA1C: 6.6 + s * d} for d in FORMER_TOLERANCE for s in (-1, 1)]
    for p in profiles:
        x = encode_patient(p)[FEATURES].to_numpy(float)[0]
        a = assess(cov, x)
        assert a[HBA1C]["status"] in ("observed", "sparse value") if a["pair"]["hba1c_recorded"] else "lo" in a[HBA1C] or a[HBA1C]["status"] == "outside", p
        assert a[GLUCOSE]["status"] in ("observed", "sparse value") if a["pair"]["glucose_recorded"] else "lo" in a[GLUCOSE] or a[GLUCOSE]["status"] == "outside", p
        assert _recorded(cov, HBA1C, p[HBA1C]) == a["pair"]["hba1c_recorded"], p
        assert _recorded(cov, GLUCOSE, p[GLUCOSE]) == a["pair"]["glucose_recorded"], p
    # The recorded form values are exactly the published recorded values.
    assert [round(3.5 + i / 10, 1) for i in range(56) if _recorded(cov, HBA1C, round(3.5 + i / 10, 1))] == cov["lab"][HBA1C]["values"]
    assert [float(g) for g in range(80, 301) if _recorded(cov, GLUCOSE, float(g))] == cov["lab"][GLUCOSE]["values"]
