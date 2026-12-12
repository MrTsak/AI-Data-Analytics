"""Apply the pre-registered selection rule, freeze the candidate list, and evaluate every candidate identically
on the 15 fixed training folds (no test data is read here)."""
import json, time, pickle, hashlib
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lib import *
from models_exp import MonoRampGAM, MonoSplineGAM, ramp_gam_from_json, bspline_gam_from_json

def pick(stage2):
    """Lowest mean log loss; among those within 1 SE of it, smallest export, then fewest downward steps."""
    rows = list(stage2.items()); best = min(r["summary"]["logloss"]["mean"] for _, r in rows)
    se = {k: r["summary"]["logloss"]["sd"] / np.sqrt(r["summary"]["logloss"]["n"]) for k, r in rows}
    kbest = min(rows, key=lambda kr: kr[1]["summary"]["logloss"]["mean"])[0]
    ok = [(k, r) for k, r in rows if r["summary"]["logloss"]["mean"] <= best + se[kbest]]
    downs = lambda r: sum(r["sensitivity"][f]["downward_gt_0_5pp"] for f in (GLU, HBA))
    k, r = min(ok, key=lambda kr: (kr[1]["size"]["bytes"], downs(kr[1]))); return k, r, [k2 for k2, _ in ok]

rf2 = json.loads((RES / "rf_stage2.json").read_text()); hgb2 = json.loads((RES / "hgb_stage2.json").read_text()); gam2 = json.loads((RES / "gam_stage2.json").read_text())
rf_k, rf_r, rf_ok = pick(rf2)
hgbA_k, hgbA, hgbA_ok = pick({k: v for k, v in hgb2.items() if v["variant"] == "A"})
hgbB_k, hgbB, hgbB_ok = pick({k: v for k, v in hgb2.items() if v["variant"] == "B"})
ramp_k, ramp, ramp_ok = pick({k: v for k, v in gam2.items() if v["kind"] == "ramp"})
spl_k, spl, spl_ok = pick({k: v for k, v in gam2.items() if v["kind"] == "spline"})

def rf_make(mf, leaf, depth, n=150):
    return lambda: RandomForestClassifier(n_estimators=n, max_features=mf, min_samples_leaf=leaf, max_depth=depth, min_samples_split=8, random_state=42, n_jobs=-1)
def hgb_make(v, lr, leaves, msl, l2):
    feats = (GLU, HBA) if v == "A" else (GLU, HBA, "age", "bmi", "hypertension", "heart_disease")
    cst = [1 if c in feats else 0 for c in FEATURES]
    return lambda: HistGradientBoostingClassifier(monotonic_cst=cst, learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2,
                                                  max_iter=500, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=42)
lr_make = lambda: Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=42))])
def export_lr(m):
    sc, clf = m.named_steps["scale"], m.named_steps["clf"]
    return {"features": FEATURES, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}
def lr_from_json(m, X):
    X = np.asarray(X, float); z = m["intercept"] + ((X - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"]); return 1 / (1 + np.exp(-z))

C = {  # id: (label, family, config, make, export, json predictor)
 "lr_prod":  ("Logistic Regression (production)", "LR", {"C": 0.1}, lr_make, export_lr, lr_from_json),
 "rf_prod":  ("Random Forest (production)", "RF", {"max_features": "sqrt", "min_samples_leaf": 1, "max_depth": 7}, rf_make("sqrt", 1, 7), export_rf, rf_from_json),
 "rf_report": ("Random Forest (report: mf 0.5, leaf 20, depth 7)", "RF", {"max_features": 0.5, "min_samples_leaf": 20, "max_depth": 7}, rf_make(0.5, 20, 7), export_rf, rf_from_json),
 "rf_opt":   ("Random Forest (optimised)", "RF", {"max_features": rf_r["mf"], "min_samples_leaf": rf_r["leaf"], "max_depth": rf_r["depth"]}, rf_make(rf_r["mf"], rf_r["leaf"], rf_r["depth"]), export_rf, rf_from_json),
 "hgb_mono2": ("Monotone HistGB (glucose, HbA1c)", "HGB", {k: hgbA[k] for k in ("lr", "leaves", "msl", "l2")}, hgb_make("A", hgbA["lr"], hgbA["leaves"], hgbA["msl"], hgbA["l2"]), export_hgb, hgb_from_json),
 "hgb_mono6": ("Monotone HistGB (6 features)", "HGB", {k: hgbB[k] for k in ("lr", "leaves", "msl", "l2")}, hgb_make("B", hgbB["lr"], hgbB["leaves"], hgbB["msl"], hgbB["l2"]), export_hgb, hgb_from_json),
 "gam_ramp": ("Monotone piecewise-linear GAM", "GAM", {"lam": ramp["lam"]}, lambda: MonoRampGAM(ramp["lam"]), lambda m: m.export(), ramp_gam_from_json),
 "gam_spline": ("Monotone cubic-spline GAM (pyGAM)", "GAM", {"lam": spl["lam"]}, lambda: MonoSplineGAM(spl["lam"]), lambda m: m.export(), bspline_gam_from_json),
}
if C["rf_opt"][2] == C["rf_report"][2]: del C["rf_report"]

frozen = {"selection_rules_sha256": sha(RES / "selection_rules.json"),
          "picked": {"rf": [rf_k, rf_ok], "hgb_A": [hgbA_k, hgbA_ok], "hgb_B": [hgbB_k, hgbB_ok], "ramp_gam": [ramp_k, ramp_ok], "spline_gam": [spl_k, spl_ok]},
          "candidates": {k: {"label": v[0], "family": v[1], "config": v[2]} for k, v in C.items()}}
(RES / "frozen_candidates.json").write_text(json.dumps(frozen, indent=1))
h = sha(RES / "frozen_candidates.json"); (RES / "frozen_candidates.sha256").write_text(h + "  frozen_candidates.json\n")
print("frozen", h, json.dumps(frozen["picked"], indent=1))

d = get_data(); X, y = d["Xtr"], d["ytr"]
bases6 = [vec(p) for p in profiles().values()]; bases = bases6 + [vec(a) for a in anchors()]
fine = {GLU: np.round(np.arange(195, 225.0001, 0.25), 2), HBA: np.round(np.arange(6.5, 7.0001, 0.01), 2)}
OUT = {}
for cid, (label, fam, cfg, make, exp_fn, json_fn) in C.items():
    t0 = time.time(); rows, oof = cv_eval(make, keep_oof=True); tcv = time.time() - t0
    t1 = time.time(); full = make().fit(X, y); tfit = time.time() - t1
    (CACHE / f"final_{cid}.pkl").write_bytes(pickle.dumps(full)); np.save(CACHE / f"oof_final_{cid}.npy", oof)
    ex = exp_fn(full); sz = size_report(ex, f"frozen_{cid}"); pr = lambda Z, m=full: m.predict_proba(Z)[:, 1]
    par = float(np.abs(json_fn(ex, X) - pr(X)).max())
    curves = {}
    for name, b in zip(profiles(), bases6):
        curves[name] = {f: (pr(sweep_matrix(b, f, GRIDS[f])) * 100).round(5).tolist() for f in (GLU, HBA, "age", "bmi")}
    finec = {k: (pr(sweep_matrix(vec(SCEN[k][0]), SCEN[k][1], fine[SCEN[k][1]])) * 100).round(5).tolist() for k in SCEN}
    nodes = int(sum(e.tree_.node_count for e in full.estimators_)) if fam == "RF" else (int(sum(len(p[0].nodes) for p in full._predictors)) if fam == "HGB" else None)
    OUT[cid] = dict(label=label, family=fam, config=cfg, cv=summarize(rows), folds=rows, train=metrics(y, pr(X), X), size=sz, nodes=nodes,
                    export_parity_python_vs_json=par, fit_seconds=tfit, cv_seconds=tcv, scenarios=scenarios(pr),
                    sensitivity=sensitivity(pr, bases), sensitivity_profiles_only=sensitivity(pr, bases6), curves=curves, fine=finec,
                    n_iter=int(getattr(full, "n_iter_", 0)) or None)
    s = OUT[cid]["cv"]; sc = OUT[cid]["scenarios"]
    print(f"{cid:11s} logloss {s['logloss']['mean']:.5f}±{s['logloss']['sd']:.5f} auc {s['auc']['mean']:.4f} ece {s['ece10q']['mean']:.4f} "
          f"A {sc['A']['before']:.2f}->{sc['A']['after']:.2f} B {sc['B']['before']:.2f}->{sc['B']['after']:.2f} size {sz['bytes']} parity {par:.1e} {time.time()-t0:.0f}s", flush=True)
    (RES / "comparison_cv.json").write_text(json.dumps(OUT, indent=1))
fine_grids = {k: v.tolist() for k, v in fine.items()}; (RES / "fine_grids.json").write_text(json.dumps(fine_grids))
