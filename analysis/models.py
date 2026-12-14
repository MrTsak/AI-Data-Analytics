"""Train and evaluate the diabetes classifiers.

Three models share one preprocessing (analysis/data.py), one stratified 80/20 split and one
evaluation (analysis/evaluation.py). Their settings come from config/pipeline.json, which
analysis/config.py checks against the frozen experimental record before anything is trained.

* Logistic Regression: frozen. When `lr_export` (the published web/data/model_lr.json) is given, it is
  rebuilt from that file and not refitted. Without it (a replacement or synthetic dataset), it is fitted
  with the same settings as the published model.
* Random Forest: the optimised configuration selected in experiments/2026-12-optimisation.
* Monotone piecewise-linear GAM (analysis/gam.py): fitted only when `include_gam` is true.

MODEL_NAMES lists the two models of the historical desktop application (legacy/customtkinter/main.py);
`best` is computed over those two only, for that application and for the compatibility fields in the
frozen exports.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analysis.config import load_config
from analysis.data import FEATURES, Dataset
from analysis.evaluation import evaluate
from analysis.gam import MonoRampGAM

RF_NAME, LR_NAME, GAM_NAME = "Random Forest", "Logistic Regression", "Monotone piecewise-linear GAM"
# The two models of the historical desktop application (legacy/customtkinter/main.py).
MODEL_NAMES = [RF_NAME, LR_NAME]
# All models, in the order the three-model interface will list them.
ALL_MODELS = [LR_NAME, RF_NAME, GAM_NAME]
MODEL_KEYS = {LR_NAME: "lr", RF_NAME: "rf", GAM_NAME: "gam"}
SEED = 42


@dataclass
class ModelResults:
    rf: RandomForestClassifier
    lr: Pipeline
    X_test: pd.DataFrame
    X_train_raw: pd.DataFrame
    fill_values: pd.Series
    y_test: pd.Series
    metrics: dict
    best: str
    gam: MonoRampGAM | None = None
    X_train: pd.DataFrame | None = None
    y_train: pd.Series | None = None
    probs: dict = field(default_factory=dict)
    lr_frozen: bool = False

    def models(self) -> dict:
        out = {LR_NAME: self.lr, RF_NAME: self.rf}
        if self.gam is not None:
            out[GAM_NAME] = self.gam
        return {n: out[n] for n in ALL_MODELS if n in out}


def split(ds: Dataset, cfg: dict | None = None):
    """The frozen stratified split; continuous gaps filled with training-partition means."""
    s = (cfg or load_config())["split"]
    X_train, X_test, y_train, y_test = train_test_split(
        ds.X, ds.y, test_size=s["test_size"], random_state=s["random_state"], stratify=ds.y)
    fill_values = X_train.mean()
    return X_train, X_test, y_train, y_test, fill_values


def fit_forest(forest: RandomForestClassifier, X, y) -> RandomForestClassifier:
    """Fit with the configured number of jobs, then predict with one job. In parallel, scikit-learn adds the
    trees' probabilities in the order the threads finish, which changes the last bit of an estimate from
    run to run; one job adds them in tree order, so every published number is reproducible to the bit.
    The trees themselves do not depend on the number of jobs."""
    forest.fit(X, y)
    return forest.set_params(n_jobs=1)


def make_rf(cfg: dict | None = None) -> RandomForestClassifier:
    return RandomForestClassifier(**(cfg or load_config())["models"]["rf"]["params"])


def make_historical_rf(cfg: dict | None = None) -> RandomForestClassifier:
    """The forest published before the three-model phase, kept as a documented baseline only."""
    return RandomForestClassifier(**(cfg or load_config())["historical_baseline"]["rf_depth7"]["params"])


def make_lr(cfg: dict | None = None) -> Pipeline:
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(**(cfg or load_config())["models"]["lr"]["params"]))])


def make_gam(cfg: dict | None = None) -> MonoRampGAM:
    c = (cfg or load_config())["models"]["gam"]
    o = c["structure"]["optimizer"]
    return MonoRampGAM(lam=c["params"]["lam"], maxiter=o["maxiter"], ftol=o["ftol"], gtol=o["gtol"])


def lr_from_export(model: dict, cfg: dict | None = None) -> Pipeline:
    """A fitted scikit-learn pipeline holding exactly the parameters of a published model_lr.json. Its
    settings are the configured ones, so clone() gives the same, unfitted estimator."""
    if model["features"] != FEATURES:
        raise ValueError("model_lr.json has a different feature order")
    scale = StandardScaler()
    scale.mean_ = np.array(model["mean"], float)
    scale.scale_ = np.array(model["scale"], float)
    scale.var_ = scale.scale_ ** 2
    scale.n_features_in_ = len(FEATURES)
    scale.feature_names_in_ = np.array(FEATURES, dtype=object)
    clf = LogisticRegression(**(cfg or load_config())["models"]["lr"]["params"])
    clf.coef_ = np.array([model["coef"]], float)
    clf.intercept_ = np.array([model["intercept"]], float)
    clf.classes_ = np.array([0, 1])
    clf.n_features_in_ = len(FEATURES)
    return Pipeline([("scale", scale), ("clf", clf)])


def train_models(ds: Dataset, include_gam: bool = False, lr_export: dict | None = None,
                 cfg: dict | None = None) -> ModelResults:
    cfg = cfg or load_config()
    X_train_raw, X_test, y_train, y_test, fill_values = split(ds, cfg)
    X_train, X_test = X_train_raw.fillna(fill_values), X_test.fillna(fill_values)
    rf = fit_forest(make_rf(cfg), X_train, y_train)
    lr = lr_from_export(lr_export, cfg) if lr_export is not None else make_lr(cfg).fit(X_train, y_train)
    gam = make_gam(cfg).fit(X_train, y_train) if include_gam else None
    if gam is not None and not gam.converged_:
        raise RuntimeError("the GAM optimiser did not converge")
    res = ModelResults(rf, lr, X_test, X_train_raw, fill_values, y_test, {}, "", gam=gam,
                       X_train=X_train, y_train=y_train, lr_frozen=lr_export is not None)
    for name, model in res.models().items():
        res.probs[name] = model.predict_proba(X_test)[:, 1]
        res.metrics[name] = evaluate(y_test, res.probs[name], cfg["evaluation"]["threshold"])
    res.best = max(MODEL_NAMES, key=lambda n: res.metrics[n]["auc"])
    return res
