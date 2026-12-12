"""Monotone HistGradientBoosting search (rules: results/selection_rules.json).
Assumption encoded by monotonic_cst=+1: holding every other input fixed, the estimate never decreases as
glucose or HbA1c rises (variant B: also age, BMI, hypertension, heart disease). This is a modelling choice.
It overrides the data at glucose 158 (0 positives of 6,737, between 155 and 159 at about 8-9%)."""
import json, time, itertools
from sklearn.ensemble import HistGradientBoostingClassifier
from lib import *

VARIANTS = {"A": (GLU, HBA), "B": (GLU, HBA, "age", "bmi", "hypertension", "heart_disease")}
def hgb(v, lr, leaves, msl, l2):
    cst = [1 if c in VARIANTS[v] else 0 for c in FEATURES]
    return lambda: HistGradientBoostingClassifier(monotonic_cst=cst, learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl,
                                                  l2_regularization=l2, max_iter=500, early_stopping=True, validation_fraction=0.1,
                                                  n_iter_no_change=20, random_state=42)
s1 = {}
for v, lr, leaves, msl, l2 in itertools.product("AB", [0.05, 0.1], [15, 31], [20, 100], [0.0, 1.0]):
    t0 = time.time(); k = f"hgb{v} lr={lr} leaves={leaves} msl={msl} l2={l2}"
    s1[k] = dict(variant=v, lr=lr, leaves=leaves, msl=msl, l2=l2, summary=summarize(cv_eval(hgb(v, lr, leaves, msl, l2), fold_ids=range(5))))
    print(f"{k:45s} logloss {s1[k]['summary']['logloss']['mean']:.5f} auc {s1[k]['summary']['auc']['mean']:.4f} {time.time()-t0:.0f}s", flush=True)
(RES / "hgb_stage1.json").write_text(json.dumps(s1, indent=1))
s2 = {}
for v in "AB":
    for r in sorted([r for r in s1.values() if r["variant"] == v], key=lambda r: r["summary"]["logloss"]["mean"])[:3]:
        k = f"hgb{v} lr={r['lr']} leaves={r['leaves']} msl={r['msl']} l2={r['l2']}"; t0 = time.time()
        s2[k] = dict(r, **family_stage2(k.replace(" ", "_").replace("=", ""), hgb(v, r["lr"], r["leaves"], r["msl"], r["l2"]), export_hgb, hgb_from_json))
        print("stage2", k, f"{s2[k]['summary']['logloss']['mean']:.5f}±{s2[k]['summary']['logloss']['sd']:.5f} size {s2[k]['size']['bytes']} parity {s2[k]['export_parity_max_abs']:.2e} {time.time()-t0:.0f}s", flush=True)
        (RES / "hgb_stage2.json").write_text(json.dumps(s2, indent=1))
