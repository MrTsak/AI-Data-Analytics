"""Evaluation metrics, curves and sensitivity results, computed from model probabilities.

Every number the dashboard or the documentation reports about model performance comes from here, so
nothing is copied by hand. Definitions (all on the held-out test partition unless stated):

* Threshold metrics (accuracy, precision, recall, F1, confusion matrix) classify an estimate >= 0.5 as
  positive.
* ROC-AUC, and PR-AUC as average precision (scikit-learn's step-wise area, no interpolation).
* Brier score: mean squared difference between estimate and outcome.
* Log loss: mean negative log-likelihood with estimates clipped to [1e-7, 1 - 1e-7], the clip used in
  the experiments (a model that gives exactly 0 or 1 would otherwise score infinity on one mistake).
* Expected calibration error (ECE): sum over bins of (bin share) x |mean estimate - observed share|,
  with 10 bins at the quantiles of the model's own estimates (duplicate edges merged).
* Curves are summarised on fixed grids so the exports stay small and contain no record-level values.
* Bootstrap: 1,000 resamples of the test rows (seed 2026), the same resamples for every model, giving
  95% percentile intervals and paired differences between models.

The test partition was examined during the earlier investigation and for the single held-out check of
the frozen candidates. It was not used to tune or choose any setting, but it is not an independent
external validation set.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

LOG_LOSS_CLIP = 1e-7
THRESHOLD = 0.5
ECE_BINS = 10
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 2026
BOOTSTRAP_METRICS = ("auc", "pr_auc", "brier", "log_loss", "ece", "recall", "precision", "f1", "accuracy")
LOWER_IS_BETTER = {"brier", "log_loss", "ece", "mce"}


def ece(y, p, bins: int = ECE_BINS, strategy: str = "quantile") -> tuple[float, float]:
    """Expected and maximum calibration error. Identical to the experiments' lib.ece."""
    y, p = np.asarray(y), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1) if strategy == "uniform" else np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    e = m = 0.0
    for b in range(len(edges) - 1):
        s = idx == b
        if s.any():
            gap = abs(p[s].mean() - y[s].mean())
            e += s.mean() * gap
            m = max(m, gap)
    return float(e), float(m)


def calibration_bins(y, p, bins: int = ECE_BINS) -> list[dict]:
    """Reliability-diagram points: per quantile bin, the mean estimate, observed share and size."""
    y, p = np.asarray(y), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        s = idx == b
        if s.any():
            out.append({"mean_estimate": float(p[s].mean()), "observed": float(y[s].mean()), "n": int(s.sum())})
    return out


def scalar_metrics(y, p, threshold: float = THRESHOLD) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pred = (p >= threshold).astype(int)
    e, m = ece(y, p)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, LOG_LOSS_CLIP, 1 - LOG_LOSS_CLIP))),
        "ece": e,
        "mce": m,
    }


def roc_points(y, p, n: int = 101) -> dict:
    """True-positive rate on a fixed false-positive-rate grid (as the published models.json)."""
    fpr, tpr, _ = roc_curve(y, p)
    grid = np.linspace(0, 1, n)
    tpr_i = np.interp(grid, fpr, tpr)
    tpr_i[0] = 0.0
    return {"fpr": grid.round(4).tolist(), "tpr": tpr_i.round(4).tolist()}


def pr_points(y, p, n: int = 101) -> dict:
    """Interpolated precision (the highest precision at this recall or above) on a fixed recall grid."""
    precision, recall, _ = precision_recall_curve(y, p)
    grid = np.linspace(0, 1, n)
    best = np.array([precision[recall >= r].max() for r in grid])
    return {"recall": grid.round(4).tolist(), "precision": best.round(4).tolist(),
            "baseline": round(float(np.mean(y)), 4)}


def evaluate(y, p, threshold: float = THRESHOLD) -> dict:
    """All metrics and curves for one model's test-set estimates."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    out = scalar_metrics(y, p, threshold)
    out["confusion"] = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1]).tolist()
    out["roc"] = roc_points(y, p)
    out["pr"] = pr_points(y, p)
    out["calibration"] = calibration_bins(y, p)
    return out


def bootstrap_indices(n: int, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> list[np.ndarray]:
    """The resamples of experiments/2026-12-optimisation/scripts/15_holdout.py, in the same order."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(resamples)]


def bootstrap(y, probs: dict[str, np.ndarray], resamples: int = BOOTSTRAP_RESAMPLES,
              seed: int = BOOTSTRAP_SEED) -> dict:
    """95% percentile intervals per model and paired differences between every pair of models."""
    y = np.asarray(y).astype(int)
    names = list(probs)
    draws = {n: {k: [] for k in BOOTSTRAP_METRICS} for n in names}
    for ii in bootstrap_indices(len(y), resamples, seed):
        for n in names:
            m = scalar_metrics(y[ii], probs[n][ii])
            for k in BOOTSTRAP_METRICS:
                draws[n][k].append(m[k])
    ci = {n: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()}
          for n, d in draws.items()}
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs[f"{a} - {b}"] = {}
            for k in ("auc", "pr_auc", "brier", "log_loss", "ece"):
                diff = np.array(draws[a][k]) - np.array(draws[b][k])
                pairs[f"{a} - {b}"][k] = {
                    "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                    "share_above_zero": float((diff > 0).mean()),
                }
    return {"resamples": resamples, "seed": seed, "ci95": ci, "paired_differences": pairs}


def sweep(predict, base: np.ndarray, feature_index: int, grid: np.ndarray) -> np.ndarray:
    """Estimates as one feature moves along `grid` with every other input fixed at `base`."""
    Z = np.tile(np.asarray(base, float), (len(grid), 1))
    Z[:, feature_index] = grid
    return np.asarray(predict(Z), float)


def sensitivity(predict, base: np.ndarray, feature_index: int, grid: np.ndarray,
                observed: np.ndarray | None = None) -> dict:
    """How the estimate changes between neighbouring grid values (in percentage points).

    `observed` (recorded values of the feature in the training rows) adds the behaviour between them:
    how many gaps contain an estimate outside the range of the estimates at the gap's two ends.
    """
    grid = np.asarray(grid, float)
    p = sweep(predict, base, feature_index, grid) * 100
    d = np.diff(p)
    i = int(np.argmax(np.abs(d)))
    out = {
        "max_step_pp": float(np.abs(d)[i]), "max_step_from": float(grid[i]), "max_step_to": float(grid[i + 1]),
        "steps_over_5pp": int((np.abs(d) > 5).sum()), "steps_over_20pp": int((np.abs(d) > 20).sum()),
        "downward_steps_over_0_5pp": int((d < -0.5).sum()),
        "min_pct": float(p.min()), "max_pct": float(p.max()),
    }
    if observed is not None:
        v = np.sort(np.asarray(observed, float))
        outside = 0
        for lo, hi in zip(v[:-1], v[1:]):
            inside = (grid > lo) & (grid < hi)
            if not inside.any():
                continue
            ends = sweep(predict, base, feature_index, np.array([lo, hi])) * 100
            if p[inside].max() > ends.max() + 0.5 or p[inside].min() < ends.min() - 0.5:
                outside += 1
        out["gaps_with_estimates_outside_their_end_values"] = outside
    return out
