"""Random Forest search around max_features 0.5 / min_samples_leaf 20 (rules: results/selection_rules.json)."""
import json, time, itertools, sys
from sklearn.ensemble import RandomForestClassifier
from lib import *

d = get_data(); stage = sys.argv[1]
def rf(mf, leaf, depth, n=150):
    return lambda: RandomForestClassifier(n_estimators=n, max_features=mf, min_samples_leaf=leaf, max_depth=depth,
                                          min_samples_split=8, random_state=42, n_jobs=-1)
key = lambda mf, leaf, depth, n=150: f"mf={mf} leaf={leaf} depth={depth} n={n}"

if stage == "1":
    out = {}; f1 = RES / "rf_stage1.json"
    if f1.exists(): out = json.loads(f1.read_text())
    for mf, leaf, depth in itertools.product([0.25, 0.33, 0.5, 0.67, 0.83, 1.0], [1, 5, 10, 20, 40, 80], [7, 10, None]):
        k = key(mf, leaf, depth)
        if k in out: continue
        t0 = time.time(); rows = cv_eval(rf(mf, leaf, depth), fold_ids=range(5))
        m0 = rf(mf, leaf, depth)().fit(d["Xtr"].iloc[folds()[0][0]], d["ytr"][folds()[0][0]])
        nodes = int(sum(e.tree_.node_count for e in m0.estimators_))
        out[k] = dict(mf=mf, leaf=leaf, depth=depth, summary=summarize(rows), nodes_fold0=nodes, seconds=time.time() - t0)
        f1.write_text(json.dumps(out, indent=1)); s = out[k]["summary"]
        print(f"{k:38s} logloss {s['logloss']['mean']:.5f} auc {s['auc']['mean']:.4f} ece {s['ece10q']['mean']:.4f} nodes {nodes} {time.time()-t0:.0f}s", flush=True)

if stage == "2":
    s1 = json.loads((RES / "rf_stage1.json").read_text())
    top = sorted(s1.values(), key=lambda r: r["summary"]["logloss"]["mean"])[:8]
    cfgs = [(r["mf"], r["leaf"], r["depth"]) for r in top]
    for c in [("sqrt", 1, 7), (0.5, 20, 7)]:   # production (min_samples_leaf default 1) and the investigation-report configuration
        if c not in cfgs: cfgs.append(c)
    out = {}
    for mf, leaf, depth in cfgs:
        t0 = time.time(); rows, oof = cv_eval(rf(mf, leaf, depth), keep_oof=True); k = key(mf, leaf, depth)
        full = rf(mf, leaf, depth)().fit(d["Xtr"], d["ytr"]); ex = export_rf(full); sz = size_report(ex, "rf_" + k.replace(" ", "_").replace("=", ""))
        pr = lambda X, m=full: m.predict_proba(X)[:, 1]
        bases = [vec(p) for p in profiles().values()] + [vec(a) for a in anchors()]
        out[k] = dict(mf=mf, leaf=leaf, depth=depth, n=150, summary=summarize(rows), folds=rows, size=sz,
                      nodes=int(sum(e.tree_.node_count for e in full.estimators_)), depth_max=int(max(e.get_depth() for e in full.estimators_)),
                      sensitivity=sensitivity(pr, bases), scenarios=scenarios(pr), train_metrics=metrics(d["ytr"], pr(d["Xtr"]), d["Xtr"]))
        np.save(CACHE / f"oof_rf_{k.replace(' ', '_')}.npy", oof)
        s = out[k]["summary"]; print(f"{k:38s} logloss {s['logloss']['mean']:.5f}±{s['logloss']['sd']:.5f} auc {s['auc']['mean']:.4f} ece {s['ece10q']['mean']:.4f} size {sz['bytes']/1e6:.2f}MB {time.time()-t0:.0f}s", flush=True)
        (RES / "rf_stage2.json").write_text(json.dumps(out, indent=1))
