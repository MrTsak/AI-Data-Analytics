"""Shared helpers for the model-optimisation experiments.

Reads an isolated copy of AI-Data-Analytics master 7095b72 (../upstream, via git archive) and the private
local dataset (upstream/data/sample.csv, a symlink, never copied or published). Writes only inside
/home/user/model-experiments. Production models and exports are never touched.
"""
import json, pickle, sys, hashlib, gzip
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, log_loss,
                             precision_score, recall_score, f1_score, accuracy_score)

EXP = Path(__file__).resolve().parents[1]
UP = EXP / "upstream"; RES = EXP / "results"; PLOTS = EXP / "plots"; EXPORTS = EXP / "exports"; CACHE = EXP / "cache"
sys.path.insert(0, str(UP))
from analysis.data import load_dataset, FEATURES, encode_patient  # noqa: E402
from analysis.models import train_models  # noqa: E402

GLU, HBA = "blood_glucose_level", "HbA1c_level"
EPS = 1e-7  # probabilities are clipped to [EPS, 1-EPS] for log loss only

def get_data():
    """Production cleaning + production 80/20 split (seed 42). Returns raw frame, X/y train, X/y test."""
    f = CACHE / "data.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    ds = load_dataset(UP / "data" / "sample.csv"); res = train_models(ds)
    Xtr = res.X_train_raw.fillna(res.fill_values).astype(float); ytr = ds.y.loc[Xtr.index].to_numpy().astype(int)
    Xte = res.X_test.astype(float); yte = np.asarray(res.y_test).astype(int)
    out = dict(raw=ds.raw, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, prod_rf=res.rf, prod_lr=res.lr)
    f.write_bytes(pickle.dumps(out)); return out

def folds():
    """15 fixed partitions: RepeatedStratifiedKFold(5 splits x 3 repeats, seed 2026) on the training split."""
    f = RES / "folds.json"
    if f.exists():
        return [(np.array(a), np.array(b)) for a, b in json.loads(f.read_text())]
    from sklearn.model_selection import RepeatedStratifiedKFold
    d = get_data(); rs = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    fl = [(a.tolist(), b.tolist()) for a, b in rs.split(d["Xtr"], d["ytr"])]
    f.write_text(json.dumps(fl)); return [(np.array(a), np.array(b)) for a, b in fl]

def ece(y, p, bins=10, strategy="quantile"):
    """Expected calibration error: sum_b (n_b/N)|mean p_b - mean y_b|. Quantile bins use estimate quantiles
    as edges (duplicates removed); uniform bins split [0,1]. Also returns MCE (largest bin gap)."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1) if strategy == "uniform" else np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    e = m = 0.0
    for b in range(len(edges) - 1):
        s = idx == b
        if s.any():
            g = abs(p[s].mean() - y[s].mean()); e += s.mean() * g; m = max(m, g)
    return float(e), float(m)

def regions(X):
    g, h = np.asarray(X[GLU]), np.asarray(X[HBA]); rule = (g >= 220) | (h >= 6.8)
    return rule, ~rule & (g >= 126) & (h >= 5.7)

def metrics(y, p, X=None):
    y = np.asarray(y); p = np.asarray(p, float); pc = np.clip(p, EPS, 1 - EPS); yhat = p >= 0.5
    e10q, m10q = ece(y, p); e10u, m10u = ece(y, p, strategy="uniform"); e20q, _ = ece(y, p, 20)
    out = dict(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), recall=recall_score(y, yhat),
               precision=precision_score(y, yhat, zero_division=0), f1=f1_score(y, yhat), accuracy=accuracy_score(y, yhat),
               brier=brier_score_loss(y, p), logloss=log_loss(y, pc), ece10q=e10q, mce10q=m10q, ece10u=e10u, mce10u=m10u, ece20q=e20q)
    if X is not None:
        rule, mid = regions(X)
        out.update(mid_auc=roc_auc_score(y[mid], p[mid]), mid_brier=brier_score_loss(y[mid], p[mid]), mid_ece10q=ece(y[mid], p[mid])[0],
                   rule_mean=float(p[rule].mean()), rule_min=float(p[rule].min()), low_max=float(p[~rule & ~mid].max()))
    return {k: float(v) for k, v in out.items()}

def vec(p):
    return encode_patient(p).astype(float).to_numpy()[0]

def patient(**kw):
    base = dict(gender="Female", age=42.0, bmi=27.3, hypertension=0, heart_disease=0,
                smoking_history="No Info", HbA1c_level=5.5, blood_glucose_level=138.0)
    base.update(kw); return base

# The user's two reported scenarios (smoking "No Info", the website default)
SCEN = {"A": (patient(blood_glucose_level=210.0), GLU, 210.0, 211.0),
        "B": (patient(age=51.0, bmi=31.9, blood_glucose_level=210.0, HbA1c_level=6.7), HBA, 6.7, 6.8)}

def profiles():
    """Same six profiles as the investigation (two scenarios + four built from dataset medians)."""
    return json.loads((EXP / "investigation" / "sensitivity.json").read_text())["profiles"]

GRIDS = {GLU: np.arange(80, 300.001, 1.0), HBA: np.round(np.arange(3.5, 9.0001, 0.1), 1),
         "age": np.arange(1, 80.001, 1.0), "bmi": np.round(np.arange(10, 60.0001, 0.1), 1)}

def anchors(n=400):
    """Training-split records used only as sweep starting points (labels unused, aggregates only)."""
    d = get_data(); a = d["raw"].loc[d["Xtr"].index].sample(n, random_state=3)
    cols = ["gender", "age", "bmi", "hypertension", "heart_disease", "smoking_history", HBA, GLU]
    return [{c: r[c] for c in cols} for _, r in a.iterrows()]

def sweep_matrix(base_vec, f, grid):
    Z = np.tile(base_vec, (len(grid), 1)); Z[:, FEATURES.index(f)] = grid
    return pd.DataFrame(Z, columns=FEATURES)

def observed_values(f):
    return np.sort(get_data()["raw"][f].unique())

def gap_intervals(f):
    """Open intervals between consecutive observed values of a lab feature (all of them hold no records)."""
    v = observed_values(f); return list(zip(v[:-1], v[1:]))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def size_report(obj, name):
    """Write a compact JSON export and return raw / gzip sizes in bytes."""
    p = EXPORTS / f"{name}.json"; s = json.dumps(obj, separators=(",", ":")); p.write_text(s)
    return dict(file=str(p.relative_to(EXP)), bytes=len(s.encode()), gzip_bytes=len(gzip.compress(s.encode(), 9)))

def export_rf(model):
    """Same format as production web/data/model_rf.json (scripts/export_web.py export_rf)."""
    trees = []
    for est in model.estimators_:
        t = est.tree_; value = t.value[:, 0, :]; prob = value[:, 1] / value.sum(axis=1); leaf = t.children_left == -1
        trees.append({"f": np.where(leaf, -1, t.feature).tolist(), "t": np.where(leaf, 0, t.threshold).tolist(),
                      "l": t.children_left.tolist(), "r": t.children_right.tolist(), "v": np.where(leaf, np.round(prob, 8), 0).tolist()})
    return {"features": FEATURES, "trees": trees}

def export_hgb(model):
    """HistGradientBoostingClassifier: per-tree arrays; raw = baseline + sum(leaf values); p = sigmoid(raw).
    Splits compare the float64 input with num_threshold using <= (no missing values in this data)."""
    trees = []
    for it in model._predictors:
        nd = it[0].nodes; leaf = nd["is_leaf"].astype(bool)
        trees.append({"f": np.where(leaf, -1, nd["feature_idx"]).astype(int).tolist(), "t": np.where(leaf, 0, nd["num_threshold"]).tolist(),
                      "l": nd["left"].astype(int).tolist(), "r": nd["right"].astype(int).tolist(), "v": np.where(leaf, nd["value"], 0).tolist()})
    return {"features": FEATURES, "base": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}

def hgb_from_json(m, X):
    X = np.asarray(X, float); out = np.full(len(X), m["base"])
    for tr in m["trees"]:
        f, t, l, r, v = (np.asarray(tr[k]) for k in "ftlrv")
        n = np.zeros(len(X), int)
        for _ in range(64):
            inner = f[n] != -1
            if not inner.any(): break
            go_left = X[np.arange(len(X)), np.where(inner, f[n], 0)] <= t[n]
            n = np.where(inner, np.where(go_left, l[n], r[n]), n)
        out += v[n]
    return 1 / (1 + np.exp(-out))

def rf_from_json(m, X):
    X = np.asarray(X, dtype=np.float32).astype(np.float64); total = np.zeros(len(X))
    for tr in m["trees"]:
        f, t, l, r, v = (np.asarray(tr[k]) for k in "ftlrv"); n = np.zeros(len(X), int)
        for _ in range(256):
            inner = f[n] != -1
            if not inner.any(): break
            go_left = X[np.arange(len(X)), np.where(inner, f[n], 0)] <= t[n]
            n = np.where(inner, np.where(go_left, l[n], r[n]), n)
        total += v[n]
    return total / len(m["trees"])

def sensitivity(predict, bases, feats=(GLU, HBA, "age", "bmi")):
    """Adjacent-step changes (percentage points) on the website grid for each base patient vector.
    predict: DataFrame -> probabilities. Returns aggregate stats per feature, plus behaviour inside data gaps."""
    out = {}
    for f in feats:
        grid = GRIDS[f]; steps, locs, downs = [], [], 0; peaks = 0; inside_max = []
        gaps = gap_intervals(f) if f in (GLU, HBA) else []
        for b in bases:
            p = predict(sweep_matrix(b, f, grid)) * 100; d = np.diff(p)
            steps.append(np.abs(d)); locs.append(float(grid[int(np.argmax(np.abs(d)))])); downs += int((d < -0.5).sum())
            for lo, hi in gaps:  # a peak/dip inside a gap: an interior value outside the range of the two observed ends
                ins = (grid > lo) & (grid < hi)
                if not ins.any(): continue
                plo, phi = p[np.argmin(np.abs(grid - lo))], p[np.argmin(np.abs(grid - hi))]
                if p[ins].max() > max(plo, phi) + 0.5 or p[ins].min() < min(plo, phi) - 0.5: peaks += 1
        A = np.concatenate(steps)
        out[f] = dict(max_pp=float(A.max()), mean_pp=float(A.mean()), median_pp=float(np.median(A)), p95_pp=float(np.percentile(A, 95)),
                      p99_pp=float(np.percentile(A, 99)), **{f"n_gt_{t}": int((A > t).sum()) for t in (5, 10, 20, 50)},
                      share_gt_20=float((A > 20).mean()), steps=int(A.size), downward_gt_0_5pp=downs,
                      peaks_inside_gaps=peaks, top_location=float(pd.Series(locs).mode()[0]))
    return out

def scenarios(predict):
    out = {}
    for k, (pat, f, a, b) in SCEN.items():
        base = vec(pat); p = predict(sweep_matrix(base, f, np.array([a, b]))) * 100
        out[k] = dict(before=float(p[0]), after=float(p[1]), change=float(p[1] - p[0]))
    return out

def cv_eval(make, fold_ids=None, keep_oof=False, fit_kw=None):
    """Fit make() on each fixed training fold, score its out-of-fold predictions. Returns per-fold metrics
    and, optionally, the out-of-fold predictions of repeat 1 (folds 0-4) for calibration plots."""
    d = get_data(); X, y = d["Xtr"], d["ytr"]; fl = folds(); fold_ids = range(len(fl)) if fold_ids is None else fold_ids
    rows, oof = [], np.full(len(y), np.nan)
    for k in fold_ids:
        a, b = fl[k]; m = make().fit(X.iloc[a], y[a], **(fit_kw or {}))
        p = m.predict_proba(X.iloc[b])[:, 1]; rows.append(dict(fold=k, **metrics(y[b], p, X.iloc[b])))
        if keep_oof and k < 5: oof[b] = p
    return (rows, oof) if keep_oof else rows

def summarize(rows):
    df = pd.DataFrame(rows).drop(columns="fold")
    return {c: dict(mean=float(df[c].mean()), sd=float(df[c].std(ddof=1)), n=int(len(df))) for c in df.columns}

def family_stage2(name, make, export_fn, json_fn):
    """15-fold CV summary + full-training fit, export size, export parity and lab-axis sensitivity (selection tie-breaks)."""
    d = get_data(); rows, oof = cv_eval(make, keep_oof=True); full = make().fit(d["Xtr"], d["ytr"])
    ex = export_fn(full); sz = size_report(ex, name); pr = lambda X: full.predict_proba(X)[:, 1]
    par = float(np.abs(json_fn(ex, d["Xtr"].iloc[:5000]) - pr(d["Xtr"].iloc[:5000])).max())
    bases = [vec(p) for p in profiles().values()] + [vec(a) for a in anchors()]
    np.save(CACHE / f"oof_{name}.npy", oof)
    return dict(summary=summarize(rows), folds=rows, size=sz, export_parity_max_abs=par,
                sensitivity=sensitivity(pr, bases, feats=(GLU, HBA)), scenarios=scenarios(pr))
