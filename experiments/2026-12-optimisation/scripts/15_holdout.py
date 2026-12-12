"""Single held-out evaluation of the frozen candidates. Refuses to run if the frozen list or the selection rules
changed after freezing. The test partition was already examined in the earlier investigation (production RF and
LR only); these results confirm the cross-validation picture and were not used to choose anything."""
import json, pickle
import numpy as np
from lib import *

frozen_hash = (RES / "frozen_candidates.sha256").read_text().split()[0]
assert sha(RES / "frozen_candidates.json") == frozen_hash, "frozen_candidates.json changed after freezing"
frozen = json.loads((RES / "frozen_candidates.json").read_text())
assert frozen["selection_rules_sha256"] == sha(RES / "selection_rules.json"), "selection rules changed"
d = get_data(); Xte, yte = d["Xte"], d["yte"]; rng = np.random.default_rng(2026); B = 1000
idx = [rng.integers(0, len(yte), len(yte)) for _ in range(B)]
OUT = {"frozen_sha256": frozen_hash, "n_test": int(len(yte)), "bootstrap": B, "results": {}}
for cid in frozen["candidates"]:
    m = pickle.loads((CACHE / f"final_{cid}.pkl").read_bytes()); p = m.predict_proba(Xte)[:, 1]
    res = metrics(yte, p, Xte); boots = {k: [] for k in ("auc", "pr_auc", "brier", "logloss", "ece10q", "recall", "precision", "f1", "accuracy")}
    for ii in idx:
        mm = metrics(yte[ii], p[ii])
        for k in boots: boots[k].append(mm[k])
    OUT["results"][cid] = dict(point=res, ci95={k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()})
    np.save(CACHE / f"test_pred_{cid}.npy", p)
    print(cid, {k: round(v, 4) for k, v in res.items() if k in ("auc", "pr_auc", "brier", "logloss", "ece10q", "precision", "recall")}, flush=True)
(RES / "holdout.json").write_text(json.dumps(OUT, indent=1))
