"""The exact evaluation curves and permutation importance (scripts/export_evaluation.py).

Without the dataset: the published curves.json and importance.json against the published metrics, the
manifest and their own definitions; the curve functions against scikit-learn on synthetic estimates.
With the original dataset: a fresh export is byte-identical to the published files.
"""
import hashlib
import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from analysis.config import ROOT, load_config, sha256_file
from analysis.data import FEATURES, SMOKING_LEVELS
from scripts import export_evaluation as E
from tests.conftest import WEB_DATA

CFG = load_config()
CURVES = json.loads((WEB_DATA / "curves.json").read_text())
IMPORTANCE = json.loads((WEB_DATA / "importance.json").read_text())
MODELS = json.loads((WEB_DATA / "models.json").read_text())
MANIFEST = json.loads((ROOT / "reproducibility" / "evaluation_manifest.json").read_text())
NAMES = MODELS["models"]


# ---------- the published curves ----------

def test_curves_cover_the_three_models_and_the_test_partition():
    assert CURVES["schema"] == "curves-v1"
    assert list(CURVES["models"]) == NAMES
    assert CURVES["positives"] == MODELS["evaluation"]["test_positives"] == CFG["split"]["positives_test"]
    assert CURVES["positives"] + CURVES["negatives"] == MODELS["evaluation"]["test_records"]


@pytest.mark.parametrize("name", NAMES)
def test_roc_curve_is_exact_and_reproduces_the_reported_auc(name):
    c = CURVES["models"][name]["roc"]
    fp, tp = np.array(c["fp"]), np.array(c["tp"])
    N, P = CURVES["negatives"], CURVES["positives"]
    # Cumulative counts from the origin to (all negatives, all positives), never decreasing.
    assert (fp[0], tp[0]) == (0, 0) and (fp[-1], tp[-1]) == (N, P)
    assert (np.diff(fp) >= 0).all() and (np.diff(tp) >= 0).all()
    # Not a resampled grid: hundreds of vertices, and the vertical segment at a false-positive rate of 0.
    assert len(fp) > 1000 and len(fp) != 101
    assert fp[1] == 0 and tp[1] > 0
    auc = E.auc_from_roc(fp, tp, N, P)
    assert abs(auc - MODELS["metrics"][name]["auc"]) < 1e-6
    assert abs(auc - CURVES["models"][name]["auc"]) < 1e-6


@pytest.mark.parametrize("name", NAMES)
def test_pr_curve_steps_give_average_precision(name):
    c = CURVES["models"][name]["pr"]
    fp, tp = np.array(c["fp"]), np.array(c["tp"])
    assert (np.diff(fp) >= 0).all() and (np.diff(tp) >= 0).all() and tp[-1] == CURVES["positives"]
    ap = E.ap_from_pr(fp, tp, CURVES["positives"])
    # Step-weighted (scikit-learn's average_precision_score), equal to the published value.
    assert abs(ap - MODELS["metrics"][name]["pr_auc"]) < 1e-6
    assert abs(ap - CURVES["models"][name]["average_precision"]) < 1e-6
    # The trapezoidal area of the same points is a different quantity, and is not what is reported.
    precision = tp / (tp + fp)
    recall = np.r_[0, tp / CURVES["positives"]]
    trapezoid = float(np.sum(np.diff(recall) * (np.r_[precision[0], precision][1:] + np.r_[precision[0], precision][:-1]) / 2))
    assert trapezoid != pytest.approx(ap, abs=1e-9)


def test_curves_hold_no_threshold_or_record_level_field():
    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)
    assert set(keys(CURVES)) == {"schema", "about", "negatives", "positives", "models", "roc", "pr", "fp", "tp",
                                 "auc", "average_precision"} | set(NAMES)


def test_published_calibration_bins_are_the_actual_quantile_bins():
    bins = {n: len(MODELS["metrics"][n]["calibration"]) for n in NAMES}
    assert bins == {"Logistic Regression": 10, "Random Forest": 6, "Monotone piecewise-linear GAM": 10}
    rf = MODELS["metrics"]["Random Forest"]["calibration"]
    assert rf[0]["n"] == 9613 and sum(b["n"] for b in rf) == MODELS["evaluation"]["test_records"]
    for n in NAMES:
        assert sum(b["n"] for b in MODELS["metrics"][n]["calibration"]) == MODELS["evaluation"]["test_records"]


# ---------- the published importance ----------

def test_importance_method_is_the_approved_one():
    assert IMPORTANCE["schema"] == "permutation-importance-v1"
    assert (IMPORTANCE["metric"], IMPORTANCE["partition"], IMPORTANCE["repeats"], IMPORTANCE["seed"]) == ("roc_auc_decrease", "test", 30, 2026)
    assert IMPORTANCE["shared_permutations"] is True and IMPORTANCE["interval"] == [2.5, 97.5]
    assert len(IMPORTANCE["inputs"]) == 8
    assert IMPORTANCE["inputs"]["smoking_history"] == list(SMOKING_LEVELS.values())
    grouped = [c for cols in IMPORTANCE["inputs"].values() for c in cols]
    assert sorted(grouped) == sorted(FEATURES)
    assert "not a confidence interval" in IMPORTANCE["about"] and "not causal" in IMPORTANCE["about"]


@pytest.mark.parametrize("name", NAMES)
def test_importance_values_are_consistent(name):
    m = IMPORTANCE["models"][name]
    assert abs(m["baseline_auc"] - MODELS["metrics"][name]["auc"]) < 1e-6
    for g, r in m["inputs"].items():
        assert r["p2_5"] <= r["mean"] <= r["p97_5"], g
    # HbA1c and glucose lead for every model (the result reported in the D1 checkpoint).
    top = sorted(m["inputs"], key=lambda g: -m["inputs"][g]["mean"])[:2]
    assert top == ["HbA1c_level", "blood_glucose_level"]


def test_negative_importance_is_kept_not_clamped():
    lows = [r["p2_5"] for m in IMPORTANCE["models"].values() for r in m["inputs"].values()]
    assert min(lows) < 0


def test_manifest_records_inputs_and_outputs():
    for name, rec in MANIFEST["files"].items():
        b = (WEB_DATA / name).read_bytes()
        assert hashlib.sha256(b).hexdigest() == rec["sha256"] and len(b) == rec["bytes"] and rec["schema"] == E.SCHEMAS[name]
    assert sorted(MANIFEST["files"]) == sorted(E.FILES)
    assert MANIFEST["dataset_sha256"] == CFG["dataset"]["sha256"] and MANIFEST["frozen_dataset"] is True
    for k in ("lr", "rf", "gam"):
        assert MANIFEST["models"][k]["sha256"] == CFG["models"][k]["export_sha256"] == sha256_file(WEB_DATA / f"model_{k}.json")
    assert MANIFEST["models_json_sha256"] == sha256_file(WEB_DATA / "models.json")
    assert MANIFEST["importance"]["seed"] == 2026 and MANIFEST["importance"]["repeats"] == 30
    assert set(MANIFEST["versions"]) == {"python", "numpy", "scikit-learn", "scipy"}
    for n in NAMES:
        c = MANIFEST["consistency"][n]
        assert c["calibration_counts_match"] is True
        assert c["calibration_bins"] == c["calibration_bins_published"]


# ---------- the curve functions against scikit-learn ----------

def _estimates(seed, n=3000, ties=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    p = np.clip(rng.normal(0.2 + 0.4 * y, 0.2), 0, 1)
    if ties:
        p = np.round(p, 2)  # many tied estimates, like the forest's
        p[: n // 3] = 0.0
    return y, p


@pytest.mark.parametrize("seed,ties", [(1, False), (2, True), (3, True)])
def test_curve_functions_match_scikit_learn(seed, ties):
    y, p = _estimates(seed, ties=ties)
    N, P = int((y == 0).sum()), int(y.sum())
    fp, tp = E.roc_vertices(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    assert np.array_equal(np.array(fp) / N, fpr) and np.allclose(np.array(tp) / P, tpr, atol=0)
    assert E.auc_from_roc(fp, tp, N, P) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    pfp, ptp = E.pr_vertices(y, p)
    precision, recall, _ = precision_recall_curve(y, p, drop_intermediate=True)
    got_p = np.array(ptp) / (np.array(ptp) + np.array(pfp))
    assert np.allclose(got_p[::-1], precision[:-1], atol=1e-15) and np.allclose((np.array(ptp) / P)[::-1], recall[:-1], atol=1e-15)
    assert E.ap_from_pr(pfp, ptp, P) == pytest.approx(average_precision_score(y, p), abs=1e-12)


# ---------- permutation importance mechanics ----------

class _Recorder:
    """A stand-in model: records each input matrix and scores by the glucose column."""
    def __init__(self):
        self.seen = []

    def __call__(self, model, X):
        self.seen.append(X.copy())
        return X[:, FEATURES.index("blood_glucose_level")] / 300


def _small(seed=0, n=400):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, len(FEATURES)))
    X[:, FEATURES.index("blood_glucose_level")] = rng.uniform(80, 300, n)
    X[:, FEATURES.index("age")] = rng.uniform(0, 80, n)
    level = rng.integers(0, 6, n)
    for i, col in enumerate(SMOKING_LEVELS.values()):
        X[:, FEATURES.index(col)] = (level == i).astype(float)
    y = (X[:, FEATURES.index("blood_glucose_level")] + rng.normal(0, 40, n) > 200).astype(int)
    return X, y


def test_importance_is_reproducible_and_shares_permutations():
    X, y = _small()
    a, b = _Recorder(), _Recorder()
    ra = E.export_importance(X, y, {"A": (a, None), "B": (b, None)})
    rb = E.export_importance(X, y, {"A": (_Recorder(), None), "B": (_Recorder(), None)})
    assert ra == rb
    # The same permuted matrices for both models, in the same order.
    assert len(a.seen) == len(b.seen) == 1 + 8 * E.REPEATS
    assert all(np.array_equal(x, z) for x, z in zip(a.seen, b.seen))
    # Only glucose matters to the stand-in model: shuffling anything else changes nothing.
    for g, r in ra["models"]["A"]["inputs"].items():
        if g != "blood_glucose_level":
            assert r == {"mean": 0.0, "p2_5": 0.0, "p97_5": 0.0}, g
    assert ra["models"]["A"]["inputs"]["blood_glucose_level"]["mean"] > 0.1


def test_smoking_columns_are_permuted_together():
    X, y = _small(1)
    rec = _Recorder()
    E.export_importance(X, y, {"A": (rec, None)})
    smoke = [FEATURES.index(c) for c in SMOKING_LEVELS.values()]
    others = [i for i in range(len(FEATURES)) if i not in smoke]
    groups = list(E.INPUTS)
    start = 1 + groups.index("smoking_history") * E.REPEATS
    for Z in rec.seen[start:start + E.REPEATS]:
        # Every row still has at most one smoking category, and the rows moved as whole blocks.
        assert (Z[:, smoke].sum(axis=1) <= 1).all()
        assert np.array_equal(Z[:, others], X[:, others])
        assert not np.array_equal(Z[:, smoke], X[:, smoke])
        assert sorted(map(tuple, Z[:, smoke])) == sorted(map(tuple, X[:, smoke]))


# ---------- with the original dataset ----------

def test_fresh_export_is_byte_identical(real_dataset, tmp_path):
    E.main(tmp_path, data_path=real_dataset)
    for name in E.FILES:
        assert (tmp_path / name).read_bytes() == (WEB_DATA / name).read_bytes(), name
