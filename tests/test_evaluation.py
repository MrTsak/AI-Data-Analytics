"""Metric definitions (analysis/evaluation.py), checked against hand calculations. No dataset needed."""
import json

import numpy as np
import pytest

from analysis.evaluation import (bootstrap, bootstrap_indices, calibration_bins, ece, evaluate, pr_points,
                                 roc_points, scalar_metrics, sensitivity)
from tests.conftest import WEB_DATA

Y = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 1])
P = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.4, 0.05, 0.9, 0.5, 0.8])


def test_threshold_metrics_by_hand():
    m = scalar_metrics(Y, P)
    # >= 0.5 is positive: predicted positives are 0.6, 0.7, 0.9, 0.5, 0.8 -> tp 3, fp 2, fn 1 (0.4), tn 4.
    assert (m["precision"], m["recall"], m["accuracy"]) == (3 / 5, 3 / 4, 7 / 10)
    assert m["f1"] == pytest.approx(2 * 3 / (2 * 3 + 2 + 1), abs=1e-15)
    assert evaluate(Y, P)["confusion"] == [[4, 2], [1, 3]]


def test_auc_brier_log_loss_by_hand():
    m = scalar_metrics(Y, P)
    pos, neg = P[Y == 1], P[Y == 0]
    pairs = [(a > b) + 0.5 * (a == b) for a in pos for b in neg]
    assert m["auc"] == pytest.approx(np.mean(pairs), abs=1e-15)
    assert m["brier"] == pytest.approx(np.mean((P - Y) ** 2), abs=1e-15)
    assert m["log_loss"] == pytest.approx(-np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P)), abs=1e-12)


def test_log_loss_clip_keeps_certain_mistakes_finite():
    m = scalar_metrics(np.array([0, 1, 1]), np.array([1.0, 1.0, 0.5]))
    assert np.isfinite(m["log_loss"])
    assert m["log_loss"] == pytest.approx((-np.log(1e-7) - np.log(1 - 1e-7) - np.log(0.5)) / 3, abs=1e-9)


def test_pr_auc_is_average_precision_by_hand():
    order = np.argsort(-P)
    y = Y[order]
    precision_at = np.cumsum(y) / np.arange(1, len(y) + 1)
    assert scalar_metrics(Y, P)["pr_auc"] == pytest.approx(np.sum(precision_at[y == 1]) / y.sum(), abs=1e-15)


def test_ece_by_hand_and_calibration_bins_agree():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 1000)
    y = (rng.uniform(0, 1, 1000) < p).astype(int)
    e, mce = ece(y, p)
    bins = calibration_bins(y, p)
    assert len(bins) == 10 and sum(b["n"] for b in bins) == 1000
    assert all(b["n"] == 100 for b in bins)  # equal-count bins for distinct estimates
    assert e == pytest.approx(sum(b["n"] / 1000 * abs(b["mean_estimate"] - b["observed"]) for b in bins), abs=1e-15)
    assert mce == pytest.approx(max(abs(b["mean_estimate"] - b["observed"]) for b in bins), abs=1e-15)
    # A perfectly calibrated constant estimate has no calibration error.
    assert ece(np.array([0, 1] * 50), np.full(100, 0.5))[0] == 0


def test_curves_are_on_fixed_grids_and_monotone():
    roc, pr = roc_points(Y, P), pr_points(Y, P)
    assert len(roc["fpr"]) == len(roc["tpr"]) == 101 and roc["tpr"][0] == 0 and roc["tpr"][-1] == 1
    assert np.all(np.diff(roc["tpr"]) >= 0)
    assert len(pr["recall"]) == len(pr["precision"]) == 101
    assert np.all(np.diff(pr["precision"]) <= 0)  # interpolated precision never rises with recall
    assert pr["baseline"] == round(Y.mean(), 4) and pr["precision"][-1] >= Y.mean()


def test_bootstrap_is_deterministic_paired_and_uses_the_experiment_resamples():
    a = bootstrap(Y, {"a": P, "b": 1 - P}, resamples=50)
    b = bootstrap(Y, {"a": P, "b": 1 - P}, resamples=50)
    assert json.dumps(a) == json.dumps(b)
    idx = bootstrap_indices(10, 3)
    rng = np.random.default_rng(2026)
    assert all(np.array_equal(i, rng.integers(0, 10, 10)) for i in idx)
    d = a["paired_differences"]["a - b"]["auc"]
    assert d["ci95"][0] <= d["ci95"][1] and 0 <= d["share_above_zero"] <= 1


def test_sensitivity_by_hand():
    grid = np.arange(0, 5.0)
    step = lambda Z: np.where(Z[:, 0] >= 3, 0.9, 0.1) - 0.01 * (Z[:, 0] == 1)
    s = sensitivity(step, np.zeros(2), 0, grid, observed=np.array([0.0, 4.0]))
    assert s["max_step_pp"] == pytest.approx(80, abs=1e-9) and (s["max_step_from"], s["max_step_to"]) == (2, 3)
    assert s["steps_over_20pp"] == 1 and s["downward_steps_over_0_5pp"] == 1
    assert s["gaps_with_estimates_outside_their_end_values"] == 1  # the dip at 1 lies below both ends


def test_published_metrics_hold_every_reported_measure():
    m = json.loads((WEB_DATA / "models.json").read_text())
    want = {"accuracy", "precision", "recall", "f1", "auc", "pr_auc", "brier", "log_loss", "ece", "mce",
            "confusion", "roc", "pr", "calibration"}
    for name in m["models"]:
        mm = m["metrics"][name]
        assert set(mm) == want, name
        assert sum(b["n"] for b in mm["calibration"]) == m["evaluation"]["test_records"]
        assert all(b["n"] >= 1000 for b in mm["calibration"]), "calibration bins are large aggregates"
        lo_hi = m["bootstrap"]["ci95"][name]
        for k in ("auc", "pr_auc", "brier", "log_loss", "ece"):
            assert lo_hi[k][0] <= mm[k] <= lo_hi[k][1], (name, k)
    assert m["evaluation"]["threshold"] == 0.5 and m["evaluation"]["log_loss_clip"] == 1e-7
    assert "not an independent external validation" in m["evaluation"]["partition"]
    assert m["evaluation"]["lr_source"] == "published model_lr.json (not refitted)"
    assert set(m["bootstrap"]["paired_differences"]) == {f"{a} - {b}" for i, a in enumerate(m["models"]) for b in m["models"][i + 1:]}


def test_published_sensitivity_results_describe_each_model():
    s = json.loads((WEB_DATA / "models.json").read_text())["sensitivity"]
    assert set(s["profiles"]) == {"Scenario A", "Scenario B", "Audit fixture"}
    for name, by_profile in s["results"].items():
        for prof, by_feature in by_profile.items():
            assert set(by_feature) == {"blood_glucose_level", "HbA1c_level"}
    gam = s["results"]["Monotone piecewise-linear GAM"]
    assert all(r[f]["downward_steps_over_0_5pp"] == 0 for r in gam.values() for f in r)
    # The Random Forest's large steps stay visible in the results; nothing smooths them.
    assert s["results"]["Random Forest"]["Scenario A"]["blood_glucose_level"]["max_step_pp"] > 90
