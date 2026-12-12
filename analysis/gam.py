"""Monotone piecewise-linear generalised additive model (logistic link).

The model adds separate effects on the logit:

* blood glucose and HbA1c: piecewise linear, with a knot at every value of the feature that occurs in
  the training rows, and never decreasing as the value rises (non-negative segment slopes);
* age and BMI: piecewise linear on fixed knots, unconstrained, inputs clipped to the knot range;
* every other feature: one linear coefficient.

Between two recorded lab values the logit is the straight line between the two learned end points. That
is an assumption of the model, not something the data show. A small ridge penalty (lam) on all slopes
keeps the logit finite where the training labels are fully deterministic.

This is the model selected in experiments/2026-12-optimisation (candidate "gam_ramp", class MonoRampGAM in
scripts/models_exp.py), with one change: the lab knots are taken from the rows passed to fit() (the
training partition) instead of the full cleaned dataset. For the published dataset the two sets are
identical, so the fitted model and its export are unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin

from analysis.data import FEATURES

GLUCOSE, HBA1C = "blood_glucose_level", "HbA1c_level"
LAB = (GLUCOSE, HBA1C)
AGE_KNOTS = [0, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80]
BMI_KNOTS = [10, 15, 18.5, 22, 25, 27, 30, 35, 40, 50, 60, 96]
TERMS = (GLUCOSE, HBA1C, "age", "bmi")
LINEAR = [c for c in FEATURES if c not in TERMS]


def ramps(x, knots) -> np.ndarray:
    """Piecewise-linear basis: one column per segment [k_j, k_j+1], rising from 0 to 1 across it and flat
    outside it. sum_j beta_j * ramp_j(x) is linear between knots and equals sum_{i<j} beta_i at knot j."""
    k = np.asarray(knots, float)
    x = np.asarray(x, float)[:, None]
    return np.clip((x - k[:-1]) / (k[1:] - k[:-1]), 0, 1)


def _json_knots(values) -> list:
    """Knots as JSON numbers: whole numbers when every knot is whole (glucose is recorded in whole mg/dL),
    otherwise floats. Only the text of the export depends on this, not the values. It reproduces the
    frozen experimental export byte for byte, where the knots kept the dataset's column types."""
    return [int(v) for v in values] if all(float(v).is_integer() for v in values) else [float(v) for v in values]


class MonoRampGAM(BaseEstimator, ClassifierMixin):
    def __init__(self, lam: float = 1e-5, maxiter: int = 5000, ftol: float = 1e-12, gtol: float = 1e-8):
        self.lam, self.maxiter, self.ftol, self.gtol = lam, maxiter, ftol, gtol

    def _frame(self, X) -> pd.DataFrame:
        return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, float), columns=FEATURES)

    def _design(self, X) -> np.ndarray:
        X = self._frame(X)
        return np.hstack([
            ramps(X[GLUCOSE], self.knots_[GLUCOSE]), ramps(X[HBA1C], self.knots_[HBA1C]),
            ramps(np.clip(X["age"], AGE_KNOTS[0], AGE_KNOTS[-1]), AGE_KNOTS),
            ramps(np.clip(X["bmi"], BMI_KNOTS[0], BMI_KNOTS[-1]), BMI_KNOTS),
            X[LINEAR].to_numpy(float),
        ])

    def fit(self, X, y):
        X = self._frame(X)
        # Knots: every distinct lab value in the rows used for fitting (the training partition).
        self.knots_ = {f: np.sort(X[f].unique()).tolist() for f in LAB}
        D = self._design(X)
        y = np.asarray(y, float)
        n, k = D.shape
        n_mono = len(self.knots_[GLUCOSE]) - 1 + len(self.knots_[HBA1C]) - 1

        def objective(w):
            b0, b = w[0], w[1:]
            z = b0 + D @ b
            p = 1 / (1 + np.exp(-z))
            loss = np.mean(np.logaddexp(0, z) - y * z) + self.lam * b @ b
            grad = D.T @ (p - y) / n + 2 * self.lam * b
            return loss, np.concatenate([[np.mean(p - y)], grad])

        bounds = [(None, None)] + [(0, None)] * n_mono + [(None, None)] * (k - n_mono)
        r = minimize(objective, np.zeros(k + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=self.maxiter, ftol=self.ftol, gtol=self.gtol))
        self.coef_, self.converged_, self.n_iter_ = r.x, bool(r.success), int(r.nit)
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X) -> np.ndarray:
        return self.coef_[0] + self._design(X) @ self.coef_[1:]

    def predict_proba(self, X) -> np.ndarray:
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.c_[1 - p, p]

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def export(self) -> dict:
        """Exact export (schema ramp-gam-v1), in the same key order as the frozen experimental export."""
        knots = [_json_knots(self.knots_[GLUCOSE]), _json_knots(self.knots_[HBA1C]), AGE_KNOTS, BMI_KNOTS]
        out, i = {"type": "ramp-gam", "intercept": float(self.coef_[0]), "terms": []}, 1
        for name, kn in zip(TERMS, knots):
            m = len(kn) - 1
            out["terms"].append({"feature": name, "knots": kn, "coef": self.coef_[i:i + m].tolist(), "clip": [kn[0], kn[-1]]})
            i += m
        out["linear"] = {c: float(v) for c, v in zip(LINEAR, self.coef_[i:])}
        out["features"] = FEATURES
        return out
