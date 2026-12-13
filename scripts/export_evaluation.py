"""Export the exact evaluation curves and the permutation importance of the three frozen models.

Usage:  python -m scripts.export_evaluation [out_dir]

Writes two aggregate files (no record, estimate or classification threshold is written):

* curves.json (schema curves-v1): the exact ROC and precision-recall curves on the held-out test
  partition, as cumulative counts of false and true positives at each retained vertex.
  - ROC: scikit-learn's roc_curve vertices (collinear points dropped; the origin and the vertical segment
    at a false-positive rate of 0 are kept). Straight lines between the vertices give exactly the reported
    ROC-AUC.
  - Precision-recall: precision_recall_curve vertices (points that cannot change the step curve dropped).
    Average precision is the step-wise sum sum_n (R_n - R_(n-1)) P_n (scikit-learn's
    average_precision_score); drawing precision as a step (each recall interval takes the precision at its
    right end) gives exactly that area. It is not the trapezoidal area.
* importance.json (schema permutation-importance-v1): for each model and each of the eight original
  inputs, the decrease in ROC-AUC when that input is shuffled across the test partition (the five encoded
  smoking columns are shuffled together), 30 repeats, seed 2026. The same row permutations are used for
  all three models. Intervals are the 2.5th-97.5th percentiles over the repeats: permutation variability,
  not a confidence interval. Negative values are kept.

The models are never refitted: estimates come from the published JSON exports (web/data/model_*.json)
through the reference evaluators in analysis/exported.py, which match the browser to within 1e-9.

With the original dataset (identified by its SHA-256 in config/pipeline.json) and the default output
directory it also writes reproducibility/evaluation_manifest.json. With any other dataset it writes to the
given directory only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.config import load_config, sha256_file  # noqa: E402
from analysis.data import FEATURES, SMOKING_LEVELS, load_dataset  # noqa: E402
from analysis.evaluation import calibration_bins  # noqa: E402
from analysis.exported import PREDICTORS  # noqa: E402
from analysis.models import ALL_MODELS, MODEL_KEYS, split  # noqa: E402

PUBLISHED = ROOT / "web" / "data"
MANIFEST = ROOT / "reproducibility" / "evaluation_manifest.json"
FILES = ["curves.json", "importance.json"]
SCHEMAS = {"curves.json": "curves-v1", "importance.json": "permutation-importance-v1"}
REPEATS = 30
SEED = 2026
# The eight original inputs; the encoded smoking categories are permuted together as one input.
INPUTS = {
    "gender": ["gender_male"], "age": ["age"], "hypertension": ["hypertension"],
    "heart_disease": ["heart_disease"], "bmi": ["bmi"], "HbA1c_level": ["HbA1c_level"],
    "blood_glucose_level": ["blood_glucose_level"], "smoking_history": list(SMOKING_LEVELS.values()),
}


# ---------- curves ----------

def _counts(y: np.ndarray, p: np.ndarray):
    """Cumulative false and true positives at each distinct estimate, from the highest down (as
    scikit-learn's _binary_clf_curve)."""
    order = np.argsort(p, kind="mergesort")[::-1]
    ps, ys = p[order], y[order]
    last = np.r_[np.where(np.diff(ps))[0], len(ys) - 1]
    tp = np.cumsum(ys)[last]
    fp = 1 + last - tp
    return fp.astype(int), tp.astype(int)


def roc_vertices(y, p):
    """ROC vertices as counts, with collinear points dropped exactly as roc_curve(drop_intermediate=True)
    and the origin prepended."""
    fp, tp = _counts(y, p)
    if len(fp) > 2:
        keep = np.where(np.r_[True, np.logical_or(np.diff(fp, 2), np.diff(tp, 2)), True])[0]
        fp, tp = fp[keep], tp[keep]
    return np.r_[0, fp].tolist(), np.r_[0, tp].tolist()


def pr_vertices(y, p):
    """Precision-recall vertices as counts, highest threshold first. Points inside a run of equal true
    positives are dropped except the run's ends (precision_recall_curve(drop_intermediate=True)): they add
    nothing to the step curve or to average precision."""
    fp, tp = _counts(y, p)
    if len(tp) > 2:
        keep = np.where(np.r_[True, np.logical_or(np.diff(tp[:-1]), np.diff(tp[1:])), True])[0]
        fp, tp = fp[keep], tp[keep]
    return fp.tolist(), tp.tolist()


def auc_from_roc(fp, tp, negatives, positives) -> float:
    x, y = np.asarray(fp) / negatives, np.asarray(tp) / positives
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def ap_from_pr(fp, tp, positives) -> float:
    fp, tp = np.asarray(fp, float), np.asarray(tp, float)
    precision = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
    recall = np.r_[0.0, tp / positives]
    return float(np.sum(np.diff(recall) * precision))


def export_curves(y: np.ndarray, probs: dict) -> dict:
    negatives, positives = int((y == 0).sum()), int(y.sum())
    out = {"schema": SCHEMAS["curves.json"],
           "about": ("Exact ROC and precision-recall curves on the held-out test partition, as cumulative counts "
                     "(fp, tp) at each retained vertex. False-positive rate = fp / negatives, true-positive rate "
                     "= recall = tp / positives, precision = tp / (tp + fp). ROC: straight lines between vertices "
                     "(their area is ROC-AUC). Precision-recall: a step curve, each recall interval taking the "
                     "precision at its right end (its area is average precision, not the trapezoidal area)."),
           "negatives": negatives, "positives": positives, "models": {}}
    for name, p in probs.items():
        rfp, rtp = roc_vertices(y, p)
        pfp, ptp = pr_vertices(y, p)
        out["models"][name] = {
            "roc": {"fp": rfp, "tp": rtp},
            "pr": {"fp": pfp, "tp": ptp},
            "auc": round(auc_from_roc(rfp, rtp, negatives, positives), 6),
            "average_precision": round(ap_from_pr(pfp, ptp, positives), 6),
        }
    return out


# ---------- permutation importance ----------

def _auc(y, p) -> float:
    fp, tp = roc_vertices(y, p)
    return auc_from_roc(fp, tp, int((y == 0).sum()), int(y.sum()))


def export_importance(X: np.ndarray, y: np.ndarray, models: dict) -> dict:
    rng = np.random.default_rng(SEED)
    # One set of row permutations, drawn in input order then repeat order, shared by every model.
    perms = {g: [rng.permutation(len(X)) for _ in range(REPEATS)] for g in INPUTS}
    out = {"schema": SCHEMAS["importance.json"],
           "about": ("Decrease in ROC-AUC on the held-out test partition when one input is shuffled across its "
                     "rows (the five encoded smoking columns together), averaged over the repeats. The range is "
                     "the 2.5th-97.5th percentile over the repeats: permutation variability, not a confidence "
                     "interval. A global description of each model; not causal, not an explanation of one "
                     "estimate. Shuffling can create unrealistic combinations of inputs, and correlated inputs "
                     "share their effect. Not used to select inputs or to change any model."),
           "metric": "roc_auc_decrease", "partition": "test", "repeats": REPEATS, "seed": SEED,
           "inputs": {g: cols for g, cols in INPUTS.items()}, "shared_permutations": True,
           "interval": [2.5, 97.5], "models": {}}
    for name, (predict, model) in models.items():
        base = _auc(y, predict(model, X))
        res = {}
        for g, cols in INPUTS.items():
            idx = [FEATURES.index(c) for c in cols]
            drops = []
            for perm in perms[g]:
                Z = X.copy()
                Z[:, idx] = X[perm][:, idx]
                drops.append(base - _auc(y, predict(model, Z)))
            d = np.array(drops)
            res[g] = {"mean": round(float(d.mean()), 6),
                      "p2_5": round(float(np.percentile(d, 2.5)), 6),
                      "p97_5": round(float(np.percentile(d, 97.5)), 6)}
        out["models"][name] = {"baseline_auc": round(base, 6), "inputs": res}
    return out


# ---------- main ----------

def _dump(data) -> str:
    return json.dumps(data, separators=(",", ":"))


def test_partition(data_path: Path | None = None, cfg: dict | None = None):
    cfg = cfg or load_config()
    path = Path(data_path) if data_path else ROOT / cfg["dataset"]["file"]
    ds = load_dataset(path)
    _, X_test, _, y_test, fill = split(ds, cfg)
    return path, X_test.fillna(fill)[FEATURES].to_numpy(float), y_test.to_numpy().astype(int)


def main(out_dir: str | Path = PUBLISHED, data_path: str | Path | None = None, model_dir: str | Path = PUBLISHED,
         manifest: str | Path | None = None) -> dict:
    cfg = load_config()
    path, X, y = test_partition(data_path, cfg)
    model_dir = Path(model_dir)
    models = {n: (PREDICTORS[MODEL_KEYS[n]], json.loads((model_dir / f"model_{MODEL_KEYS[n]}.json").read_text()))
              for n in ALL_MODELS}
    probs = {n: f(m, X) for n, (f, m) in models.items()}
    texts = {"curves.json": _dump(export_curves(y, probs)), "importance.json": _dump(export_importance(X, y, models))}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        (out / name).write_text(texts[name])
    checks = consistency(y, probs, json.loads(texts["curves.json"]), model_dir / "models.json")
    if manifest:
        write_manifest(Path(manifest), out, path, model_dir, cfg, checks)
    return checks


def consistency(y, probs: dict, curves: dict, models_json: Path) -> dict:
    """The exported curves against the published metrics and calibration bins (same test partition)."""
    published = json.loads(models_json.read_text()) if models_json.exists() else None
    out = {}
    for name, p in probs.items():
        c = curves["models"][name]
        row = {"roc_vertices": len(c["roc"]["fp"]), "pr_vertices": len(c["pr"]["fp"]),
               "auc_from_curve": c["auc"], "average_precision_from_curve": c["average_precision"],
               "calibration_bins": len(calibration_bins(y, p))}
        if published:
            m = published["metrics"][name]
            row["auc_published"], row["average_precision_published"] = m["auc"], m["pr_auc"]
            row["calibration_bins_published"] = len(m["calibration"])
            row["calibration_counts_match"] = [b["n"] for b in calibration_bins(y, p)] == [b["n"] for b in m["calibration"]]
        out[name] = row
    return out


def _versions() -> dict:
    import platform

    import scipy
    import sklearn

    return {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__}


def write_manifest(path: Path, out: Path, data_path: Path, model_dir: Path, cfg: dict, checks: dict) -> None:
    files = {}
    for name in FILES:
        b = (out / name).read_bytes()
        files[name] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "schema": SCHEMAS[name]}
    manifest = {
        "about": "Generated by scripts/export_evaluation.py. Inputs and outputs of the exact curves and the permutation "
                 "importance. No model is refitted; no record or estimate is written.",
        "dataset_sha256": sha256_file(data_path),
        "frozen_dataset": sha256_file(data_path) == cfg["dataset"]["sha256"],
        "config_sha256": sha256_file(ROOT / "config" / "pipeline.json"),
        "partition": {"name": "held-out test partition", "records": int(cfg["split"]["rows_test"]),
                      "positives": int(cfg["split"]["positives_test"]),
                      "split": {k: cfg["split"][k] for k in ("test_size", "random_state", "stratify")},
                      "note": cfg["evaluation"]["partition"]},
        "models": {k: {"export": f"web/data/model_{k}.json", "sha256": sha256_file(model_dir / f"model_{k}.json")}
                   for k in ("lr", "rf", "gam")},
        "models_json_sha256": sha256_file(model_dir / "models.json"),
        "importance": {"metric": "roc_auc_decrease", "repeats": REPEATS, "seed": SEED,
                       "rng": "numpy.random.default_rng", "shared_permutations": True,
                       "inputs": INPUTS},
        "versions": _versions(),
        "consistency": checks,
        "files": files,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else PUBLISHED
    cfg = load_config()
    frozen = sha256_file(ROOT / cfg["dataset"]["file"]) == cfg["dataset"]["sha256"]
    if target.resolve() == PUBLISHED.resolve() and not frozen:
        sys.exit("web/data is only written from the original dataset")
    result = main(target, manifest=MANIFEST if target.resolve() == PUBLISHED.resolve() else None)
    print(json.dumps(result, indent=1))
