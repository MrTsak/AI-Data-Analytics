"""Synthetic parity inputs (no dataset records): random patients across the full input ranges, including values
between grid steps and between recorded lab values, plus the two scenario sweeps. Expected outputs come from the
fitted Python models (not from their JSON exports), so the JS check covers export + evaluator together."""
import json, pickle
import numpy as np, pandas as pd
from lib import *

rng = np.random.default_rng(7); n = 3000; smoking = ["No Info", "never", "former", "current", "not current", "ever"]
pts = [patient(gender=rng.choice(["Female", "Male"]), age=float(rng.uniform(0.08, 80)), bmi=float(rng.uniform(10.01, 95.69)),
               hypertension=int(rng.integers(0, 2)), heart_disease=int(rng.integers(0, 2)), smoking_history=str(rng.choice(smoking)),
               HbA1c_level=float(rng.uniform(3.5, 9.0)), blood_glucose_level=float(rng.uniform(80, 300))) for _ in range(n)]
X = pd.DataFrame([vec(p) for p in pts], columns=FEATURES)
for k, (pat, f, a, b) in SCEN.items():
    X = pd.concat([X, sweep_matrix(vec(pat), f, GRIDS[f])], ignore_index=True)
frozen = json.loads((RES / "frozen_candidates.json").read_text())
kind = {"LR": "LR", "RF": "RF", "HGB": "HGB"}
models = {}
for cid, c in frozen["candidates"].items():
    m = pickle.loads((CACHE / f"final_{cid}.pkl").read_bytes())
    k = kind.get(c["family"]) or ("ramp" if cid == "gam_ramp" else "spline")
    models[cid] = {"kind": k, "expected": m.predict_proba(X)[:, 1].tolist()}
(RES / "parity_inputs.json").write_text(json.dumps({"x": X.to_numpy().tolist(), "models": models}))
print(len(X), list(models))
