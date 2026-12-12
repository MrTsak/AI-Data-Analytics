"""Pipeline tests on the deterministic SYNTHETIC dataset (tests/synthetic.py).

They need no download and run in continuous integration. They show that loading, cleaning,
training, evaluation, clustering and export behave as intended. The synthetic model scores say
nothing about real-world or medical validity; the original-dataset tests in test_data.py,
test_models.py, test_clustering.py and test_export.py check the published results.
"""
import json

import numpy as np
import pandas as pd
import pytest

from analysis.clustering import cluster_patients
from analysis.data import FEATURES, SMOKING_LABELS, encode_patient, load_dataset
from analysis.models import MODEL_NAMES, train_models
from analysis.exported import predict_gam
from scripts.export_web import FILES, main, rf_predict_from_json
from tests import synthetic
from tests.conftest import ROOT, assert_parity, lr_predict_from_json

SMOKING_COLS = [f for f in FEATURES if f.startswith("smoking_")]


@pytest.fixture(scope="module")
def ds(synthetic_csv):
    return load_dataset(synthetic_csv)


@pytest.fixture(scope="module")
def results(ds):
    return train_models(ds)


@pytest.fixture(scope="module")
def messy_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic_messy") / "SYNTHETIC_messy_diabetes.csv"
    synthetic.make_messy(synthetic.make_synthetic()).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def exported(tmp_path_factory, synthetic_csv):
    out = tmp_path_factory.mktemp("synthetic_web_data")
    assert ROOT not in out.parents, "synthetic exports must be written outside the repository"
    return out, main(out, data_path=synthetic_csv)


def _load(d, name):
    return json.loads((d / name).read_text())


# ---------- the generator ----------

def test_generator_is_deterministic():
    assert synthetic.make_synthetic().equals(synthetic.make_synthetic())
    assert not synthetic.make_synthetic().equals(synthetic.make_synthetic(seed=synthetic.SEED + 1))


def test_synthetic_files_stay_outside_the_repository(synthetic_csv, messy_csv):
    for path in (synthetic_csv, messy_csv):
        assert ROOT not in path.parents
    # The only CSV the repository may hold is the locally downloaded original dataset.
    skip = {".git", ".venv", "venv", "env", "node_modules"}
    csvs = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.csv")
            if not skip & set(p.relative_to(ROOT).parts)]
    assert set(csvs) <= {"data/sample.csv"}


# ---------- loading and cleaning ----------

def test_duplicates_and_other_gender_removed(ds):
    assert ds.n_original == synthetic.N_ORIGINAL
    assert ds.n_duplicates == synthetic.N_DUPLICATES
    assert ds.n_other_gender == synthetic.N_OTHER_GENDER
    assert len(ds.raw) == synthetic.N_CLEAN
    assert not ds.raw.duplicated().any()
    assert set(ds.raw["gender"]) == {"Female", "Male"}


def test_features_one_hot(ds):
    assert list(ds.X.columns) == FEATURES
    assert (ds.X[SMOKING_COLS].sum(axis=1) <= 1).all()
    no_info = ds.raw["smoking_history"] == "No Info"
    assert (ds.X.loc[no_info, SMOKING_COLS].sum(axis=1) == 0).all()
    assert len(ds.X) == len(ds.y) == len(ds.raw)


def test_encode_patient_matches_X(ds):
    for i in [0, 5, 123, 2345]:
        enc = encode_patient(ds.raw.iloc[i].to_dict())
        assert list(enc.columns) == FEATURES
        pd.testing.assert_series_equal(enc.iloc[0].astype(float), ds.X.iloc[i].astype(float), check_names=False)


def test_missing_values_and_unknown_categories(messy_csv):
    ds = load_dataset(messy_csv)
    # Duplicates are counted before the other steps; blank and unrecognised genders are
    # excluded like "Other"; rows without an outcome are dropped.
    assert ds.n_duplicates == synthetic.N_DUPLICATES
    assert ds.n_other_gender == synthetic.N_OTHER_GENDER + 10 + 5
    assert len(ds.raw) == synthetic.N_CLEAN - 10 - 5 - 5
    assert set(ds.raw["gender"]) == {"Female", "Male"}
    assert set(ds.raw["diabetes"]) == {0, 1}
    # Unknown or missing smoking values become "No info".
    assert set(ds.raw["smoking_history"]) <= set(SMOKING_LABELS)
    # Missing yes/no values take the most common value; the columns stay binary.
    for col in ("hypertension", "heart_disease"):
        assert ds.X[col].notna().all() and set(ds.X[col]) <= {0.0, 1.0}
    # Continuous gaps are kept for the split-time fill in train_models.
    assert ds.X["bmi"].isna().sum() == 10
    assert ds.X["HbA1c_level"].isna().sum() == 5
    assert ds.X.drop(columns=["bmi", "HbA1c_level"]).notna().all().all()


# ---------- training and evaluation ----------

def test_metrics_sane(results):
    for name in MODEL_NAMES:
        m = results.metrics[name]
        assert m["auc"] > 0.9
        for k in ("accuracy", "precision", "recall", "f1", "auc"):
            assert 0 <= m[k] <= 1
        assert sum(map(sum, m["confusion"])) == len(results.y_test)


def test_split_is_stratified_80_20(ds, results):
    assert len(results.y_test) == int(np.ceil(0.2 * len(ds.y)))
    assert abs(results.y_test.mean() - ds.y.mean()) < 0.005


def test_best_is_max_auc(results):
    assert results.best == max(MODEL_NAMES, key=lambda n: results.metrics[n]["auc"])


def test_roc_downsampled(results):
    for name in MODEL_NAMES:
        roc = results.metrics[name]["roc"]
        assert len(roc["fpr"]) == len(roc["tpr"]) <= 101
        assert roc["fpr"][0] == 0 and roc["tpr"][0] == 0
        assert roc["fpr"][-1] == 1 and roc["tpr"][-1] == 1


def test_missing_values_filled_from_training_rows_only(synthetic_csv):
    gaps = slice(None, None, 50)
    ds = load_dataset(synthetic_csv)
    ds.X.loc[ds.X.index[gaps], "bmi"] = np.nan
    res = train_models(ds)
    assert not res.X_test.isna().any().any()
    assert np.isclose(res.fill_values["bmi"], res.X_train_raw["bmi"].mean())
    # Test rows with a gap receive exactly the training-set mean.
    test_gaps = res.X_test.index.intersection(ds.X.index[gaps])
    assert len(test_gaps) > 0
    assert np.allclose(res.X_test.loc[test_gaps, "bmi"], res.fill_values["bmi"])
    # Changing every test-row value leaves the split and the fill value unchanged.
    ds2 = load_dataset(synthetic_csv)
    ds2.X.loc[ds2.X.index[gaps], "bmi"] = np.nan
    ds2.X.loc[res.X_test.index, "bmi"] = 999.0
    res2 = train_models(ds2)
    assert list(res2.X_test.index) == list(res.X_test.index)
    assert res2.fill_values["bmi"] == res.fill_values["bmi"]


# ---------- clustering ----------

def test_cluster_order_stable(ds):
    a = cluster_patients(ds.raw, seed=0)
    b = cluster_patients(ds.raw, seed=42)
    assert np.allclose(a.centers.values, b.centers.values, atol=0.05)
    assert a.centers["HbA1c_level"].is_monotonic_increasing


def test_cluster_descriptions_match_data(ds):
    c = cluster_patients(ds.raw)
    assert len(c.descriptions) == 3 == len(c.sizes) == len(c.diabetes_rate)
    assert sum(c.sizes) == len(ds.raw)
    for i, text in enumerate(c.descriptions):
        assert f"{c.diabetes_rate[i] * 100:.1f}%" in text
    ranked = np.argsort(c.diabetes_rate)
    assert c.descriptions[ranked[-1]].startswith("Highest risk")
    assert c.descriptions[ranked[0]].startswith("Lowest risk")


def test_clustering_tolerates_missing_values(ds):
    messy = ds.raw.copy()
    messy.loc[messy.index[::100], "bmi"] = np.nan
    assert sum(cluster_patients(messy).sizes) == len(messy)


# ---------- export ----------

def test_export_schema(exported, ds):
    d, _ = exported
    assert sorted(p.name for p in d.iterdir()) == sorted(FILES)
    summary = _load(d, "summary.json")
    assert {k: summary[k] for k in ("n_original", "n_duplicates", "n_other_gender", "n_rows")} == {
        "n_original": synthetic.N_ORIGINAL, "n_duplicates": synthetic.N_DUPLICATES,
        "n_other_gender": synthetic.N_OTHER_GENDER, "n_rows": synthetic.N_CLEAN}
    ex = _load(d, "explore.json")
    assert set(ex["histograms"]) == {"age", "bmi", "HbA1c_level", "blood_glucose_level"}
    h = ex["histograms"]["bmi"]
    assert len(h["edges"]) == 31 and len(h["neg"]) == len(h["pos"]) == 30
    assert set(ex["categories"]) == {"gender", "smoking_history", "hypertension", "heart_disease"}
    assert len(ex["correlation"]["matrix"]) == len(ex["correlation"]["labels"])
    cl = _load(d, "clusters.json")
    assert len(cl["centers"]) == 3
    assert cl["grid"] and all(g["n"] >= 5 for g in cl["grid"])
    assert "sample" not in cl and sum(g["n"] for g in cl["grid"]) <= len(ds.raw)
    models = _load(d, "models.json")
    assert {"schema", "models", "metrics", "bootstrap", "evaluation", "best", "importances", "lr_coefs",
            "sensitivity"} <= models.keys()
    assert models["evaluation"]["lr_source"] == "fitted on this dataset"
    assert len(models["models"]) == 3 and set(models["metrics"]) == set(models["models"])
    assert _load(d, "model_gam.json")["type"] == "ramp-gam"
    assert _load(d, "coverage.json")["source"] == "training partition only"
    assert {"features", "mean", "scale", "coef", "intercept"} <= _load(d, "model_lr.json").keys()
    assert set(_load(d, "form.json")["numeric"]) == {"age", "bmi", "HbA1c_level", "blood_glucose_level"}
    assert len(_load(d, "parity.json")) == 198


def test_rf_size_under_2mb(exported):
    d, _ = exported
    assert (d / "model_rf.json").stat().st_size < 2_000_000


def test_rf_json_matches_sklearn(exported):
    d, ctx = exported
    model = _load(d, "model_rf.json")
    X = ctx.X_test.iloc[:500]
    got = np.array([rf_predict_from_json(model, row) for row in X.to_numpy()])
    assert_parity(got, ctx.rf.predict_proba(X)[:, 1])


def test_lr_json_matches_sklearn(exported):
    d, ctx = exported
    model = _load(d, "model_lr.json")
    assert model["features"] == FEATURES
    X = ctx.X_test
    assert_parity(lr_predict_from_json(model, X.to_numpy()), ctx.lr.predict_proba(X)[:, 1])


def test_gam_json_matches_its_model(exported):
    d, ctx = exported
    model = _load(d, "model_gam.json")
    assert model["features"] == FEATURES and ctx.gam.converged_
    assert_parity(predict_gam(model, ctx.X_test.to_numpy()), ctx.gam.predict_proba(ctx.X_test)[:, 1], tolerance=1e-12)


def test_parity_cases_match_all_three_models(exported):
    d, ctx = exported
    cases = _load(d, "parity.json")
    X = pd.DataFrame([c["input"] for c in cases])[FEATURES]
    want_gam = np.array([c["gam"] for c in cases])
    assert_parity(ctx.gam.predict_proba(X)[:, 1], want_gam, tolerance=1e-12)
    assert_parity(predict_gam(_load(d, "model_gam.json"), X.to_numpy()), want_gam, tolerance=1e-12)
    rf, lr = _load(d, "model_rf.json"), _load(d, "model_lr.json")
    want_rf, want_lr = np.array([c["rf"] for c in cases]), np.array([c["lr"] for c in cases])
    assert_parity(ctx.rf.predict_proba(X)[:, 1], want_rf, tolerance=1e-12)
    assert_parity(ctx.lr.predict_proba(X)[:, 1], want_lr, tolerance=1e-12)
    assert_parity([rf_predict_from_json(rf, row) for row in X.to_numpy()], want_rf)
    assert_parity(lr_predict_from_json(lr, X.to_numpy()), want_lr)


def test_export_handles_messy_replacement_dataset(tmp_path, messy_csv):
    out = tmp_path / "out"
    main(out, data_path=messy_csv)
    ex = _load(out, "explore.json")
    assert ex["categories"]["gender"]["labels"] == ["Female", "Male"]
    assert ex["categories"]["hypertension"]["labels"] == ["No", "Yes"]
    assert "sometimes" not in json.dumps(ex)
