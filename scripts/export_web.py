"""Run the analysis pipeline and export everything the browser dashboard needs to web/data/.

Usage:  python scripts/export_web.py [out_dir]

With the original dataset (identified by its SHA-256 in config/pipeline.json):

* model_lr.json is the frozen, published Logistic Regression, copied byte for byte. It is never refitted
  or rewritten; its metrics come from that published model.
* model_rf.json and model_gam.json are refitted with the frozen configuration, and the export stops with
  an error unless both are byte-identical to the frozen experimental exports.
* Writing to web/data also writes reproducibility/manifest.json (hashes, sizes, schemas, versions).

With any other dataset (a replacement or the synthetic test data) all three models are fitted with the
same settings and nothing is compared with the frozen record.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.clustering import cluster_patients  # noqa: E402
from analysis.config import FrozenConfigError, load_config, sha256_file  # noqa: E402
from analysis.coverage import build_coverage  # noqa: E402
from analysis.data import FEATURES, NUMERIC, SMOKING_LABELS, SMOKING_LEVELS, Dataset, encode_patient, load_dataset  # noqa: E402
from analysis.evaluation import bootstrap, sensitivity  # noqa: E402
from analysis.exported import predict_rf_one  # noqa: E402
from analysis.models import ALL_MODELS, GAM_NAME, LR_NAME, MODEL_KEYS, RF_NAME, ModelResults, train_models  # noqa: E402

FILES = ["summary.json", "explore.json", "clusters.json", "models.json", "model_lr.json",
         "model_rf.json", "model_gam.json", "form.json", "parity.json", "coverage.json"]
PUBLISHED = ROOT / "web" / "data"
MANIFEST = ROOT / "reproducibility" / "manifest.json"
CONTINUOUS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
BINS = 30
SCATTER = 3000
SEED = 42


def _r(x, nd=4):
    return [round(float(v), nd) for v in x]


def export_summary(ds: Dataset, res: ModelResults) -> dict:
    # "best" and "best_auc" are compatibility fields kept in the frozen exports; the web application does
    # not read them. They are computed over MODEL_NAMES only and make no claim about the GAM.
    return {
        "n_original": ds.n_original, "n_duplicates": ds.n_duplicates,
        "n_other_gender": ds.n_other_gender, "n_rows": len(ds.raw),
        "positive_rate": round(float(ds.y.mean()), 4),
        "best": res.best, "best_auc": round(res.metrics[res.best]["auc"], 4),
    }


def export_explore(ds: Dataset) -> dict:
    df = ds.raw
    pos = df["diabetes"] == 1
    hists = {}
    for col in CONTINUOUS:
        edges = np.linspace(df[col].min(), df[col].max(), BINS + 1)
        hists[col] = {
            "edges": _r(edges, 3),
            "neg": np.histogram(df.loc[~pos, col], edges)[0].tolist(),
            "pos": np.histogram(df.loc[pos, col], edges)[0].tolist(),
        }
    cats = {}
    for col, labels in [("gender", None), ("smoking_history", SMOKING_LABELS),
                        ("hypertension", {0: "No", 1: "Yes"}), ("heart_disease", {0: "No", 1: "Yes"})]:
        values = sorted(df[col].unique(), key=lambda v: list(labels).index(v) if labels else v)
        cats[col] = {
            "labels": [labels[v] if labels else str(v) for v in values],
            "neg": [int(((df[col] == v) & ~pos).sum()) for v in values],
            "pos": [int(((df[col] == v) & pos).sum()) for v in values],
        }
    cols = NUMERIC + ["diabetes"]
    corr = df[cols].corr()
    return {"histograms": hists, "categories": cats,
            "correlation": {"labels": cols, "matrix": [_r(row, 3) for row in corr.to_numpy()]}}


# Counts per (HbA1c, BMI, cluster) cell. Cells with fewer than MIN_CELL people are dropped, so no
# individual record or near-individual group is published.
MIN_CELL = 5


def export_clusters(ds: Dataset) -> dict:
    c = cluster_patients(ds.raw, seed=SEED)
    df = ds.raw.assign(cluster=c.labels)
    hba1c = pd.cut(df["HbA1c_level"], bins=np.arange(3.0, 9.5, 0.25), right=False)
    bmi = pd.cut(df["bmi"], bins=np.arange(10.0, 100.0, 2.0), right=False)
    mid = lambda i: round(i.mid, 3) if pd.notna(i) else np.nan
    grid = (df.assign(h=hba1c.map(mid), b=bmi.map(mid))
              .dropna(subset=["h", "b"])
              .groupby(["h", "b", "cluster"])["diabetes"].agg(n="size", diabetes="sum")
              .reset_index())
    grid = grid[grid["n"] >= MIN_CELL]
    return {
        "centers": [{k: round(float(v), 2) for k, v in row.items()} for _, row in c.centers.iterrows()],
        "sizes": c.sizes, "diabetes_rate": _r(c.diabetes_rate),
        "descriptions": c.descriptions,
        "grid": [{"HbA1c_level": float(r.h), "bmi": float(r.b), "cluster": int(r.cluster),
                  "n": int(r.n), "diabetes": int(r.diabetes)} for r in grid.itertuples()],
    }


METRIC_DECIMALS = 6
SCALARS = ("accuracy", "precision", "recall", "f1", "auc", "pr_auc", "brier", "log_loss", "ece", "mce")
# Synthetic profiles for the sensitivity summaries (no dataset record): the two reported scenarios and
# the base profile of tests/fixtures/model_scenarios.json. Smoking "No Info" is the page default.
SENSITIVITY_PROFILES = {
    "Scenario A": dict(gender="Female", age=42.0, bmi=27.3, hypertension=0, heart_disease=0,
                       smoking_history="No Info", HbA1c_level=5.5, blood_glucose_level=210.0),
    "Scenario B": dict(gender="Female", age=51.0, bmi=31.9, hypertension=0, heart_disease=0,
                       smoking_history="No Info", HbA1c_level=6.7, blood_glucose_level=210.0),
    "Audit fixture": dict(gender="Female", age=52.0, bmi=33.3, hypertension=0, heart_disease=0,
                          smoking_history="No Info", HbA1c_level=6.0, blood_glucose_level=210.0),
}
# The website's input grid for the two lab values.
SENSITIVITY_GRIDS = {"blood_glucose_level": np.arange(80, 300.001, 1.0),
                     "HbA1c_level": np.round(np.arange(3.5, 9.0001, 0.1), 1)}


def _round(v, nd=METRIC_DECIMALS):
    if isinstance(v, float):
        return round(v, nd)
    if isinstance(v, dict):
        return {k: _round(x, nd) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x, nd) for x in v]
    return v


def _predictor(model):
    return lambda Z: model.predict_proba(pd.DataFrame(np.asarray(Z, float), columns=FEATURES))[:, 1]


def export_sensitivity(res: ModelResults) -> dict:
    out = {"profiles": SENSITIVITY_PROFILES,
           "grids": {f: [float(g[0]), float(g[-1]), round(float(g[1] - g[0]), 4)] for f, g in SENSITIVITY_GRIDS.items()},
           "results": {}}
    for name, model in res.models().items():
        out["results"][name] = {}
        for pname, patient in SENSITIVITY_PROFILES.items():
            base = encode_patient(patient).astype(float).to_numpy()[0]
            out["results"][name][pname] = {
                f: sensitivity(_predictor(model), base, FEATURES.index(f), grid,
                               observed=np.sort(res.X_train[f].unique()))
                for f, grid in SENSITIVITY_GRIDS.items()}
    return _round(out, 4)


def export_models(res: ModelResults, cfg: dict) -> dict:
    clf = res.lr.named_steps["clf"]
    names = [n for n in ALL_MODELS if n in res.metrics]
    ev = cfg["evaluation"]
    boot = bootstrap(res.y_test, {n: res.probs[n] for n in names}, ev["bootstrap"]["resamples"], ev["bootstrap"]["seed"])
    return {
        "schema": cfg["export_schemas"]["models.json"],
        "models": names,
        "keys": {n: MODEL_KEYS[n] for n in names},
        "metrics": {n: _round(m) for n, m in res.metrics.items()},
        "bootstrap": _round(boot),
        "evaluation": {
            "partition": ev["partition"], "test_records": int(len(res.y_test)),
            "test_positives": int(res.y_test.sum()), "threshold": ev["threshold"],
            "log_loss_clip": ev["log_loss_clip"], "ece_bins": ev["ece_bins"], "ece_strategy": ev["ece_strategy"],
            "lower_is_better": ["brier", "log_loss", "ece", "mce"],
            "lr_source": "published model_lr.json (not refitted)" if res.lr_frozen else "fitted on this dataset",
        },
        # Compatibility field (not read by the web application); computed over Random Forest and Logistic Regression only.
        "best": res.best,
        "importances": dict(zip(FEATURES, _r(res.rf.feature_importances_))),
        "importance_method": "Random Forest mean decrease in impurity (training partition)",
        "lr_coefs": dict(zip(FEATURES, _r(clf.coef_[0]))),
        "sensitivity": export_sensitivity(res),
    }


def export_lr(res: ModelResults) -> dict:
    scale, clf = res.lr.named_steps["scale"], res.lr.named_steps["clf"]
    return {"features": FEATURES, "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
            "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}


def export_rf(res: ModelResults) -> dict:
    trees = []
    for est in res.rf.estimators_:
        t = est.tree_
        value = t.value[:, 0, :]
        prob = value[:, 1] / value.sum(axis=1)
        leaf = t.children_left == -1
        trees.append({
            "f": np.where(leaf, -1, t.feature).tolist(),
            # Thresholds kept at full precision: sklearn compares float32(x) <= threshold.
            "t": np.where(leaf, 0, t.threshold).tolist(),
            "l": t.children_left.tolist(),
            "r": t.children_right.tolist(),
            "v": np.where(leaf, np.round(prob, 8), 0).tolist(),
        })
    return {"features": FEATURES, "trees": trees}


def rf_predict_from_json(model: dict, x) -> float:
    """Reference walker mirroring web/js/models.js predictRF (see analysis/exported.py)."""
    return predict_rf_one(model, x)


def export_form(ds: Dataset) -> dict:
    numeric = {}
    steps = {"age": 1, "bmi": 0.1, "HbA1c_level": 0.1, "blood_glucose_level": 1}
    for col in CONTINUOUS:
        s = ds.raw[col]
        numeric[col] = {"min": float(s.min()), "max": float(s.max()),
                        "p01": float(s.quantile(0.01)), "p99": float(s.quantile(0.99)),
                        "mean": round(float(s.mean()), 1), "step": steps[col]}
    return {"numeric": numeric,
            "smoking": [{"value": v, "label": label} for v, label in SMOKING_LABELS.items()]}


def export_parity(ds: Dataset, res: ModelResults) -> list:
    """Synthetic inputs only: no real patient row is published. Values are drawn uniformly
    between each feature's observed range, so they cover the same space as real inputs."""
    rng = np.random.default_rng(SEED)
    n = 190
    lo, hi = ds.X.min(), ds.X.max()
    rows = []
    for _ in range(n):
        r = {"gender_male": float(rng.integers(0, 2)),
             "hypertension": float(rng.integers(0, 2)), "heart_disease": float(rng.integers(0, 2))}
        for col in CONTINUOUS:
            r[col] = float(rng.uniform(lo[col], hi[col]))
        level = rng.integers(0, len(SMOKING_LEVELS) + 1)  # last value = "No info" (all zeros)
        for i, col in enumerate(SMOKING_LEVELS.values()):
            r[col] = 1.0 if i == level else 0.0
        rows.append(r)
    X = pd.DataFrame(rows)
    # Edge cases: all-minimum, all-maximum, and midpoint inputs.
    edge = [lo, hi, (lo + hi) / 2]
    X = pd.concat([X, pd.DataFrame(edge)], ignore_index=True)
    # Five cases with a feature exactly on an RF split threshold (tests the <= branch).
    for i in range(5):
        tree = res.rf.estimators_[i].tree_
        row = X.iloc[int(rng.integers(len(X)))].copy()
        row.iloc[tree.feature[0]] = float(np.float32(tree.threshold[0]))
        X.loc[len(X)] = row
    X = X[FEATURES].astype(float)
    preds = {MODEL_KEYS[n]: m.predict_proba(X)[:, 1] for n, m in res.models().items()}
    keys = [k for k in ("lr", "rf", "gam") if k in preds]
    return [{"input": dict(zip(FEATURES, row)), **{k: float(preds[k][i]) for k in keys}}
            for i, row in enumerate(X.to_numpy().tolist())]


def export_gam(res: ModelResults) -> dict:
    return res.gam.export()


def _dump(data) -> str:
    return json.dumps(data, separators=(",", ":"))


def dataset_is_frozen(path: Path, cfg: dict) -> bool:
    return sha256_file(path) == cfg["dataset"]["sha256"]


def main(out_dir: str | Path = PUBLISHED, data_path: str | Path | None = None,
         manifest: str | Path | None = None) -> ModelResults:
    cfg = load_config()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(data_path) if data_path else ROOT / cfg["dataset"]["file"]
    ds = load_dataset(path)
    frozen = dataset_is_frozen(path, cfg)
    lr_bytes = (PUBLISHED / "model_lr.json").read_bytes() if frozen else None
    if frozen and sha256_file(PUBLISHED / "model_lr.json") != cfg["models"]["lr"]["export_sha256"]:
        raise FrozenConfigError("web/data/model_lr.json is not the frozen published model")
    res = train_models(ds, include_gam=True, lr_export=json.loads(lr_bytes) if frozen else None, cfg=cfg)
    form = export_form(ds)
    payloads = {
        "summary.json": export_summary(ds, res),
        "explore.json": export_explore(ds),
        "clusters.json": export_clusters(ds),
        "models.json": export_models(res, cfg),
        "model_rf.json": export_rf(res),
        "model_gam.json": export_gam(res),
        "form.json": form,
        "parity.json": export_parity(ds, res),
        "coverage.json": build_coverage(res.X_train, res.y_train, cfg["coverage"], form["numeric"]),
    }
    texts = {name: _dump(data) for name, data in payloads.items()}
    texts["model_lr.json"] = lr_bytes.decode() if frozen else _dump(export_lr(res))
    if frozen:
        for key, name in (("rf", "model_rf.json"), ("gam", "model_gam.json")):
            got = hashlib.sha256(texts[name].encode()).hexdigest()
            if got != cfg["models"][key]["export_sha256"]:
                raise FrozenConfigError(f"{name} does not reproduce the frozen export ({got} != "
                                        f"{cfg['models'][key]['export_sha256']}); nothing was written")
    for name in FILES:
        target = out / name
        if name == "model_lr.json" and frozen and target.exists() and target.read_bytes() == lr_bytes:
            continue  # the frozen model is already there, byte for byte
        target.write_text(texts[name])
    if manifest:
        write_manifest(Path(manifest), out, path, cfg, frozen)
    return res


def _versions() -> dict:
    import platform

    import scipy
    import sklearn

    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__}


def write_manifest(path: Path, out: Path, data_path: Path, cfg: dict, frozen: bool) -> None:
    """Hashes, sizes and schema versions of the exports, and what produced them. No data."""
    files = {}
    for name in FILES:
        b = (out / name).read_bytes()
        files[name] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
                       "schema": cfg["export_schemas"].get(name, "unversioned")}
    manifest = {
        "about": "Generated by scripts/export_web.py. Hashes of the published exports and of the inputs that "
                 "produced them. Checked by tests/test_reproducibility.py without the dataset.",
        "config_sha256": sha256_file(ROOT / "config" / "pipeline.json"),
        "dataset_sha256": sha256_file(data_path) if frozen else None,
        "frozen_dataset": frozen,
        "split": {k: cfg["split"][k] for k in ("test_size", "random_state", "stratify")},
        "cross_validation": {k: cfg["cross_validation"][k] for k in ("n_splits", "n_repeats", "random_state", "folds_sha256")},
        "seeds": {"split": cfg["split"]["random_state"], "random_forest": cfg["models"]["rf"]["params"]["random_state"],
                  "logistic_regression": cfg["models"]["lr"]["params"]["random_state"],
                  "cross_validation": cfg["cross_validation"]["random_state"],
                  "bootstrap": cfg["evaluation"]["bootstrap"]["seed"], "parity_and_clusters": SEED},
        "models": {k: {"params": m["params"], "export": m["export"], "export_sha256": m["export_sha256"]}
                   for k, m in cfg["models"].items()},
        "versions": _versions(),
        "files": files,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else PUBLISHED
    main(target, manifest=MANIFEST if target.resolve() == PUBLISHED.resolve() else None)
    print(f"Wrote {len(FILES)} files to {target}")
