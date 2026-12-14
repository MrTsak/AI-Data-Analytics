"""Reference Python evaluators for the exported JSON models (mirroring web/js/models.js).

They read only the published JSON, never a fitted scikit-learn object, so they check the exports
themselves. All three are plain numerical code.
"""
from __future__ import annotations

import numpy as np

from analysis.data import FEATURES


def _matrix(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return X[None, :] if X.ndim == 1 else X


def predict_lr(model: dict, X) -> np.ndarray:
    """Logistic regression on standardised inputs (schema lr-standardised-v1)."""
    X = _matrix(X)
    z = ((X - np.array(model["mean"])) / np.array(model["scale"])) @ np.array(model["coef"]) + model["intercept"]
    return 1 / (1 + np.exp(-z))


def predict_rf_one(model: dict, x) -> float:
    """One row through every tree (schema rf-trees-v1). scikit-learn casts inputs to float32 and then
    compares them with the float64 threshold using <=; this does the same."""
    x32 = np.asarray(x, dtype=np.float32).astype(np.float64).tolist()
    total = 0.0
    for tr in model["trees"]:
        n = 0
        while tr["f"][n] != -1:
            n = tr["l"][n] if x32[tr["f"][n]] <= tr["t"][n] else tr["r"][n]
        total += tr["v"][n]
    return total / len(model["trees"])


def predict_rf(model: dict, X) -> np.ndarray:
    """Vectorised version of predict_rf_one: the same comparisons, row by row in each tree."""
    X = _matrix(X).astype(np.float32).astype(np.float64)
    rows = np.arange(len(X))
    total = np.zeros(len(X))
    for tr in model["trees"]:
        f, t, l, r, v = (np.asarray(tr[k]) for k in "ftlrv")
        n = np.zeros(len(X), dtype=int)
        while True:
            inner = f[n] != -1
            if not inner.any():
                break
            left = X[rows, np.where(inner, f[n], 0)] <= t[n]
            n = np.where(inner, np.where(left, l[n], r[n]), n)
        total += v[n]
    return total / len(model["trees"])


def gam_logit(model: dict, X) -> np.ndarray:
    """Logit of the monotone piecewise-linear GAM (schema ramp-gam-v1)."""
    X = _matrix(X)
    z = np.full(len(X), float(model["intercept"]))
    for term in model["terms"]:
        k = np.asarray(term["knots"], float)
        x = np.clip(X[:, FEATURES.index(term["feature"])], *term["clip"])[:, None]
        z = z + np.clip((x - k[:-1]) / (k[1:] - k[:-1]), 0, 1) @ np.asarray(term["coef"], float)
    for name, coef in model["linear"].items():
        z = z + coef * X[:, FEATURES.index(name)]
    return z


def predict_gam(model: dict, X) -> np.ndarray:
    return 1 / (1 + np.exp(-gam_logit(model, X)))


PREDICTORS = {"lr": predict_lr, "rf": predict_rf, "gam": predict_gam}
