"""Prototype: detect inputs the training data does not support (no website wording, no input changes).

Level 1, single features:
  - glucose / HbA1c (18 recorded values each): "observed" if the value occurs in the data; otherwise "between"
    two recorded values (lo, hi). A between-value is a "transition gap" when the observed diabetes rate differs
    strongly at the two ends (> 20 points, or 0 positives at one end and > 5% at the other), because there the
    estimate depends entirely on how the model bridges the gap.
  - age / BMI (dense, continuous): number of training records within +-1 year / +-0.5 BMI; "sparse" below 100,
    "unsupported" below 20.
Level 2, combinations: training records in the same coarse cell (10-year age band x BMI band x glucose
  interval x HbA1c interval x hypertension x heart disease). "Poorly represented" below k = 20 records. A gap
  value is mapped to both neighbouring recorded values and the better-supported cell is used.
Export would carry only thresholded flags (never counts below k, never records), so nothing identifies a person.
"""
import json, gzip
import numpy as np, pandas as pd
from lib import *

d = get_data(); raw = d["raw"].loc[d["Xtr"].index]; y = pd.Series(d["ytr"], index=raw.index)
K = 20
OBS = {f: observed_values(f) for f in (GLU, HBA)}
RATE = {f: raw.assign(y=y).groupby(f)["y"].mean() for f in (GLU, HBA)}
AGE_B = [0, 10, 20, 30, 40, 50, 60, 70, 80.01]; BMI_B = [0, 18.5, 25, 30, 35, 40, 100]

def lab_status(f, x):
    v = OBS[f]
    if np.isclose(v, x, atol=1e-9).any(): return dict(status="observed")
    if x < v[0] or x > v[-1]: return dict(status="outside range")
    hi_i = int(np.searchsorted(v, x)); lo, hi = float(v[hi_i - 1]), float(v[hi_i]); rl, rh = float(RATE[f][lo]), float(RATE[f][hi])
    trans = abs(rh - rl) > 0.20 or (min(rl, rh) == 0 and max(rl, rh) > 0.05)
    return dict(status="transition gap" if trans else "between recorded values", lo=lo, hi=hi, rate_lo=round(rl * 100, 1), rate_hi=round(rh * 100, 1))

AGE_N = np.histogram(raw["age"], bins=np.arange(0, 81.5, 0.5))[0]; BMI_N = np.histogram(raw["bmi"], bins=np.arange(10, 96.5, 0.1))[0]
def dense_status(f, x):
    if f == "age": n = int(((raw["age"] >= x - 1) & (raw["age"] <= x + 1)).sum())
    else: n = int(((raw["bmi"] >= x - 0.5) & (raw["bmi"] <= x + 0.5)).sum())
    return dict(status="unsupported" if n < K else "sparse" if n < 100 else "supported", n=">=100" if n >= 100 else n if n >= K else f"<{K}")

def cell_keys(df_or_dict):
    r = df_or_dict
    a = np.digitize(r["age"], AGE_B) - 1; b = np.digitize(r["bmi"], BMI_B) - 1
    return a, b
# Lab values enter cells by data regime (low / middle / deterministic), not exact value: within each class the two
# lab values are independent by construction, so exact-value cells would mostly measure that sampling, not coverage.
REG = {GLU: [-np.inf, 126, 220, np.inf], HBA: [-np.inf, 5.7, 6.8, np.inf]}
reg = lambda f, x: int(np.digitize([x], REG[f])[0] - 1)
TR = raw.assign(a=np.digitize(raw["age"], AGE_B) - 1, b=np.digitize(raw["bmi"], BMI_B) - 1,
                g=np.digitize(raw[GLU], REG[GLU]) - 1, h=np.digitize(raw[HBA], REG[HBA]) - 1)
CELL = TR.groupby(["a", "b", "g", "h", "hypertension", "heart_disease"]).size()

def combo_status(p):
    a = int(np.digitize([p["age"]], AGE_B)[0] - 1); b = int(np.digitize([p["bmi"]], BMI_B)[0] - 1)
    def nbrs(f, x):
        v = OBS[f]; i = int(np.searchsorted(v, x)); return sorted({float(v[j]) for j in (i - 1, i) if 0 <= j < len(v)} | ({float(x)} if np.isclose(v, x).any() else set()))
    gl = [g for g in nbrs(GLU, p[GLU]) if np.isclose(OBS[GLU], g).any()]; hl = [h for h in nbrs(HBA, p[HBA]) if np.isclose(OBS[HBA], h).any()]
    if np.isclose(OBS[GLU], p[GLU]).any(): gl = [float(p[GLU])]
    if np.isclose(OBS[HBA], p[HBA]).any(): hl = [float(p[HBA])]
    best = max(int(CELL.get((a, b, reg(GLU, g), reg(HBA, h), p["hypertension"], p["heart_disease"]), 0)) for g in gl for h in hl)
    return dict(status="well represented" if best >= K else "poorly represented", cell_n=">=%d" % K if best >= K else f"<{K}")

def assess(p):
    return {GLU: lab_status(GLU, p[GLU]), HBA: lab_status(HBA, p[HBA]), "age": dense_status("age", p["age"]),
            "bmi": dense_status("bmi", p["bmi"]), "combination": combo_status(p)}

out = {"k": K, "cells_total_possible": int(8 * 6 * 3 * 3 * 2 * 2), "cells_nonempty": int(len(CELL)), "cells_ge_k": int((CELL >= K).sum())}
# Share of training records whose own cell has fewer than k other records (how often a real input is flagged)
cn = TR.merge(CELL.rename("n").reset_index(), on=["a", "b", "g", "h", "hypertension", "heart_disease"])
out["share_training_records_in_poorly_represented_cells"] = float(((cn["n"] - 1) < K).mean())
# Website grid: how many slider positions fall in each lab status
for f in (GLU, HBA):
    st = pd.Series([lab_status(f, float(x))["status"] for x in GRIDS[f]]).value_counts().to_dict()
    out[f"grid_{f}"] = {k: int(v) for k, v in st.items()}
    out[f"transition_gaps_{f}"] = sorted({(s["lo"], s["hi"], s["rate_lo"], s["rate_hi"]) for s in (lab_status(f, float(x)) for x in GRIDS[f]) if s["status"] == "transition gap"})
for f, grid in (("age", np.arange(1, 81)), ("bmi", np.round(np.arange(10, 96, 0.1), 1))):
    out[f"grid_{f}"] = pd.Series([dense_status(f, float(x))["status"] for x in grid]).value_counts().to_dict()
    segs, cur = [], None
    for x in grid:
        st = dense_status(f, float(x))["status"]
        if cur and cur[0] == st: cur[2] = float(x)
        else:
            cur = [st, float(x), float(x)]; segs.append(cur)
    out[f"grid_{f}_segments"] = [s_ for s_ in segs if s_[0] != "supported"]
# Scenarios and profiles
cases = {"Scenario A at 210": SCEN["A"][0], "Scenario A at 211": dict(SCEN["A"][0], blood_glucose_level=211.0),
         "Scenario B at 6.7": SCEN["B"][0], "Scenario B at 6.8": dict(SCEN["B"][0], HbA1c_level=6.8),
         "Child 6, glucose 280": patient(age=6.0, bmi=17.0, blood_glucose_level=280.0, HbA1c_level=5.8),
         "Age 75, BMI 55, HT+HD": patient(age=75.0, bmi=55.0, hypertension=1, heart_disease=1, blood_glucose_level=145.0, HbA1c_level=6.0)}
cases.update(profiles())
out["cases"] = {k: assess(v) for k, v in cases.items()}
# Export size estimate of the browser data (flags only): observed lab values + per-bin status + supported-cell bitset
bitset = bytes(int(len(CELL) / 8) + 1)
flags = {"glucose_observed": OBS[GLU].tolist(), "hba1c_observed": OBS[HBA].tolist(),
         "transition_gaps": {f: out[f"transition_gaps_{f}"] for f in (GLU, HBA)},
         "age_status_halfyear": [int(dense_status("age", float(x))["status"] == "supported") for x in np.arange(0, 80.5, 0.5)],
         "bmi_status_tenth": [int(dense_status("bmi", float(x))["status"] == "supported") for x in np.round(np.arange(10, 96, 0.1), 1)],
         "supported_cells_bitset_bytes": int(np.ceil(8 * 6 * 3 * 3 * 2 * 2 / 8))}
s = json.dumps(flags, separators=(",", ":"))
out["export_estimate"] = dict(bytes=len(s), gzip_bytes=len(gzip.compress(s.encode(), 9)), note="cell ids would be computed from a fixed cell layout, not from enumeration order; this is a size estimate")
(RES / "coverage.json").write_text(json.dumps(out, indent=1, default=str))
for k, v in out["cases"].items(): print(k, json.dumps(v))
print({k: v for k, v in out.items() if k != "cases"})
