"""Experimental candidate models (scratch only). Each has fit(X, y) and predict_proba(X) like scikit-learn."""
import warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from lib import FEATURES, GLU, HBA, observed_values

LAB = (GLU, HBA)

def ramps(x, knots):
    """Piecewise-linear basis: one column per segment [k_j, k_j+1], rising 0 -> 1 across it, flat outside.
    f(x) = sum_j beta_j * ramp_j(x) is linear between knots and equals sum_{i<j} beta_i at knot j."""
    k = np.asarray(knots, float); x = np.asarray(x, float)[:, None]
    return np.clip((x - k[:-1]) / (k[1:] - k[:-1]), 0, 1)

class MonoRampGAM(BaseEstimator, ClassifierMixin):
    """Additive logistic model, monotone non-decreasing in glucose and HbA1c, piecewise linear in the logit.

    Learned: the logit at every glucose / HbA1c value present in the training data (knots = observed values),
    and age / BMI shapes on fixed knots. Assumed: between two observed lab values the logit changes linearly
    (the straight line between the two learned end points), and risk never decreases as glucose or HbA1c rises.
    Ridge penalty lam on all slopes keeps the logit finite where the data is fully deterministic."""
    AGE_K = [0, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80]
    BMI_K = [10, 15, 18.5, 22, 25, 27, 30, 35, 40, 50, 60, 96]

    def __init__(self, lam=1e-4):
        self.lam = lam

    def _design(self, X):
        X = pd.DataFrame(X, columns=FEATURES) if not isinstance(X, pd.DataFrame) else X
        blocks = [ramps(X[GLU], self.knots_[GLU]), ramps(X[HBA], self.knots_[HBA]),
                  ramps(np.clip(X["age"], 0, 80), self.AGE_K), ramps(np.clip(X["bmi"], 10, 96), self.BMI_K),
                  X[[c for c in FEATURES if c not in (GLU, HBA, "age", "bmi")]].to_numpy(float)]
        return np.hstack(blocks)

    def fit(self, X, y):
        self.knots_ = {f: observed_values(f).tolist() for f in LAB}
        D = self._design(X); y = np.asarray(y, float); n, k = D.shape
        nmono = len(self.knots_[GLU]) - 1 + len(self.knots_[HBA]) - 1
        def obj(w):
            b0, b = w[0], w[1:]; z = b0 + D @ b; p = 1 / (1 + np.exp(-z))
            ll = np.mean(np.logaddexp(0, z) - y * z) + self.lam * b @ b
            g = D.T @ (p - y) / n + 2 * self.lam * b
            return ll, np.concatenate([[np.mean(p - y)], g])
        bounds = [(None, None)] + [(0, None)] * nmono + [(None, None)] * (k - nmono)
        r = minimize(obj, np.zeros(k + 1), jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=5000, ftol=1e-12, gtol=1e-8))
        self.coef_, self.converged_ = r.x, bool(r.success); self.classes_ = np.array([0, 1]); return self

    def decision_function(self, X):
        return self.coef_[0] + self._design(X) @ self.coef_[1:]

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X))); return np.c_[1 - p, p]

    def export(self):
        """Exact export: knots and coefficients per block (the browser evaluates the same ramps)."""
        names = [GLU, HBA, "age", "bmi"]; knots = [self.knots_[GLU], self.knots_[HBA], self.AGE_K, self.BMI_K]
        out, i = {"type": "ramp-gam", "intercept": float(self.coef_[0]), "terms": []}, 1
        for nm, kn in zip(names, knots):
            m = len(kn) - 1; out["terms"].append({"feature": nm, "knots": kn, "coef": self.coef_[i:i + m].tolist(), "clip": [kn[0], kn[-1]]}); i += m
        lin = [c for c in FEATURES if c not in names]
        out["linear"] = {c: float(v) for c, v in zip(lin, self.coef_[i:])}; out["features"] = FEATURES; return out

class MonoSplineGAM(BaseEstimator, ClassifierMixin):
    """pyGAM LogisticGAM: cubic P-splines, monotone increasing in glucose and HbA1c, free smooth age and BMI,
    linear binary / smoking terms. Smoothness from the second-derivative penalty lam. In the gaps the curve is
    the smoothest monotone curve the penalty allows: an assumption, not something the data shows."""
    def __init__(self, lam=1.0, n_splines=20):
        self.lam, self.n_splines = lam, n_splines

    def fit(self, X, y):
        from pygam import LogisticGAM, s, l
        F = FEATURES; gi, hi, ai, bi = (F.index(c) for c in (GLU, HBA, "age", "bmi"))
        t = s(gi, n_splines=self.n_splines, constraints="monotonic_inc") + s(hi, n_splines=self.n_splines, constraints="monotonic_inc") \
            + s(ai, n_splines=12) + s(bi, n_splines=12)
        for i in range(len(F)):
            if i not in (gi, hi, ai, bi): t += l(i)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); self.gam_ = LogisticGAM(t, lam=self.lam, max_iter=200).fit(np.asarray(X, float), np.asarray(y))
        self.classes_ = np.array([0, 1]); return self

    def predict_proba(self, X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); p = self.gam_.predict_proba(np.asarray(X, float))
        return np.c_[1 - p, p]

    def export(self):
        """Exact export: per smooth term its edge knots, number of splines and coefficients (uniform cubic
        B-splines, linear extrapolation past the edges, as pygam.utils.b_spline_basis), plus linear terms."""
        F = FEATURES; g = self.gam_; out = {"type": "bspline-gam", "features": F, "terms": [], "linear": {}}
        for ti in range(len(g.terms)):
            term = g.terms[ti]; idx = g.terms.get_coef_indices(ti); c = g.coef_[idx]
            if term.isintercept: out["intercept"] = float(c[0])
            elif term.istensor: raise ValueError("tensor terms are not exported")
            elif type(term).__name__ == "SplineTerm":
                assert term.spline_order == 3 and term.basis == "ps"
                out["terms"].append({"feature": F[term.feature], "lo": float(term.edge_knots_[0]), "hi": float(term.edge_knots_[1]),
                                     "n": int(term.n_splines), "coef": c.tolist()})
            else:
                out["linear"][F[term.feature]] = float(c[0])
        return out

def bspline_term(x, lo, hi, n, coef):
    """Reference evaluator mirroring the planned JS: uniform cubic B-spline on [lo, hi] with n basis functions,
    linear extrapolation outside (value and slope taken at the edge)."""
    coef = np.asarray(coef, float); h = 1.0 / (n - 3); u = (np.asarray(x, float) - lo) / (hi - lo)
    def inside(u):
        q = u / h + 3; seg = np.clip(np.floor(q).astype(int), 3, n - 1); t = q - seg
        w = np.stack([(1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t ** 2 + 4) / 6, (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6, t ** 3 / 6], 1)
        dw = np.stack([-(1 - t) ** 2 / 2, (3 * t ** 2 - 4 * t) / 2, (-3 * t ** 2 + 2 * t + 1) / 2, t ** 2 / 2], 1) / h
        j = seg[:, None] - 3 + np.arange(4); ok = j < n; cj = np.where(ok, coef[np.minimum(j, n - 1)], 0)
        return (w * cj).sum(1), (dw * cj).sum(1)
    v, _ = inside(np.clip(u, 0, 1)); v0, d0 = inside(np.array([0.0])); v1, d1 = inside(np.array([1.0]))
    v = np.where(u < 0, v0[0] + d0[0] * u, v); v = np.where(u > 1, v1[0] + d1[0] * (u - 1), v); return v

def bspline_gam_from_json(m, X):
    X = pd.DataFrame(X, columns=FEATURES) if not isinstance(X, pd.DataFrame) else X
    z = np.full(len(X), m["intercept"])
    for t in m["terms"]: z = z + bspline_term(X[t["feature"]].to_numpy(float), t["lo"], t["hi"], t["n"], t["coef"])
    for c, v in m["linear"].items(): z = z + v * X[c].to_numpy(float)
    return 1 / (1 + np.exp(-z))

def ramp_gam_from_json(m, X):
    X = pd.DataFrame(X, columns=FEATURES) if not isinstance(X, pd.DataFrame) else X
    z = np.full(len(X), m["intercept"])
    for t in m["terms"]:
        z = z + ramps(np.clip(X[t["feature"]].to_numpy(float), *t["clip"]), t["knots"]) @ np.asarray(t["coef"])
    for c, v in m["linear"].items(): z = z + v * X[c].to_numpy(float)
    return 1 / (1 + np.exp(-z))
