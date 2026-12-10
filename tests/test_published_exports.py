"""Dataset-free checks of the committed web exports in web/data/ (read only, never regenerated).

They check that the published models reproduce the committed parity fixture and that the
published summaries, metrics and cluster counts are internally consistent. They cannot show
that retraining would reproduce the same models: that needs the original dataset and the
original training environment.
"""
import json
import math

import numpy as np
import pytest

from analysis.data import FEATURES
from scripts.export_web import FILES, rf_predict_from_json
from tests.conftest import WEB_DATA, lr_predict_from_json


def _load(name):
    return json.loads((WEB_DATA / name).read_text())


@pytest.fixture(scope="module")
def parity():
    cases = _load("parity.json")
    X = np.array([[c["input"][f] for f in FEATURES] for c in cases])
    return X, np.array([c["rf"] for c in cases]), np.array([c["lr"] for c in cases])


def test_all_export_files_present():
    assert sorted(p.name for p in WEB_DATA.iterdir()) == sorted(FILES)


def test_parity_fixture_has_198_cases(parity):
    X, _, _ = parity
    assert X.shape == (198, len(FEATURES))


def test_published_random_forest_matches_parity_fixture(parity):
    X, want, _ = parity
    model = _load("model_rf.json")
    assert model["features"] == FEATURES
    assert np.allclose([rf_predict_from_json(model, row) for row in X], want, atol=1e-6)


def test_published_logistic_regression_matches_parity_fixture(parity):
    X, _, want = parity
    model = _load("model_lr.json")
    assert model["features"] == FEATURES
    assert np.allclose(lr_predict_from_json(model, X), want, atol=1e-6)


def test_summary_counts_are_consistent():
    s = _load("summary.json")
    assert s["n_original"] - s["n_duplicates"] - s["n_other_gender"] == s["n_rows"]
    ex = _load("explore.json")
    for name, hist in ex["histograms"].items():
        assert sum(hist["neg"]) + sum(hist["pos"]) == s["n_rows"], name
    for name, cat in ex["categories"].items():
        assert sum(cat["neg"]) + sum(cat["pos"]) == s["n_rows"], name
        assert round(sum(cat["pos"]) / s["n_rows"], 4) == s["positive_rate"], name


def test_metrics_are_consistent_with_confusion_matrices():
    s, m = _load("summary.json"), _load("models.json")
    test_size = math.ceil(0.2 * s["n_rows"])
    positives = set()
    for name, mm in m["metrics"].items():
        (tn, fp), (fn, tp) = mm["confusion"]
        assert tn + fp + fn + tp == test_size, name
        positives.add(tp + fn)
        assert mm["recall"] == round(tp / (tp + fn), 4), name
        assert mm["precision"] == round(tp / (tp + fp), 4), name
        assert mm["accuracy"] == round((tp + tn) / test_size, 4), name
        assert mm["f1"] == round(2 * tp / (2 * tp + fp + fn), 4), name
    assert len(positives) == 1, "both models are evaluated on the same test set"
    best = max(m["metrics"], key=lambda n: m["metrics"][n]["auc"])
    assert m["best"] == s["best"] == best
    assert s["best_auc"] == round(m["metrics"][best]["auc"], 4)


def test_cluster_export_is_aggregated():
    s, cl = _load("summary.json"), _load("clusters.json")
    assert len(cl["centers"]) == 3 and sum(cl["sizes"]) == s["n_rows"]
    hba1c = [c["HbA1c_level"] for c in cl["centers"]]
    assert hba1c == sorted(hba1c)
    assert "sample" not in cl
    assert cl["grid"] and all(g["n"] >= 5 for g in cl["grid"])
    assert sum(g["n"] for g in cl["grid"]) <= s["n_rows"]
