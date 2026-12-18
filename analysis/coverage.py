"""Aggregate training-data coverage metadata for the coverage panel (export coverage-v1, plus laboratory pairs).

Everything is computed from the training partition only. The export holds thresholded flags and value
lists, never individual records and never a count of records in a coarse combination cell (record counts are
exported only for exact laboratory pairs, below).

Statuses
--------
Blood glucose and HbA1c take only 18 recorded values each in the training data.

* observed: the input equals a recorded value with at least `min_support` training records.
* sparse value: the input equals a recorded value with fewer than `min_support` records.
* between: the input lies between two neighbouring recorded values. No training record has it.
* transition: "between", and the observed share with diabetes differs sharply at the two neighbouring
  recorded values (rule below). Estimates there depend entirely on how each model bridges the gap.
* beside isolated value: "between", next to an isolated value (rule below).
* outside: below the lowest or above the highest recorded value.

Age and BMI are dense. For each value on the input grid (whole years; 0.1 BMI) the training records
within +-1 year or +-0.5 BMI are counted: "supported" from `min_support`, "sparse" from `k_anonymity`,
otherwise "unsupported".

Combinations: a coarse cell of age band x BMI band x glucose range x HbA1c range x hypertension x heart
disease. Cells with at least `k_anonymity` training records are listed; every other cell (including
empty ones) is "poorly represented". Counts are never exported.

Laboratory pairs (added in I5B, additive to coverage-v1): every exact HbA1c x blood-glucose pair that occurs
in the training partition, with the number of training records holding it. A pair is keyed by the two
values' canonical decimal strings, "<HbA1c>|<glucose>" (see `canonical_value`), so lookups compare values
exactly: an input is never rounded or moved to a nearby recorded value. Counts from 1 to 9 would be
exported as "<10" (no pair in this dataset has fewer than 27 records). No outcome count or rate is exported
for a pair, and no record.

Transition rule (minimum support)
---------------------------------
A gap (lo, hi) is a transition when all of these hold:

1. both lo and hi have at least `min_support` training records (minimum support);
2. a two-sided two-proportion z-test of the two observed shares gives p < `transition_alpha`;
3. the shares differ by more than `transition_rate_difference`, or one is 0 and the other is above
   `transition_zero_vs`.

A recorded value v is isolated when (prev, v) and (v, next) both pass the rule but (prev, next) does not:
the share at v differs sharply from both neighbours while the neighbours agree with each other. The gaps
on either side of an isolated value are reported as "beside isolated value", not as transitions,
because the data do not change regime there; one recorded value departs from its neighbours.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from analysis.data import FEATURES

GLUCOSE, HBA1C = "blood_glucose_level", "HbA1c_level"
LAB = (GLUCOSE, HBA1C)
SCHEMA = "coverage-v1"
STATUS_ORDER = ["observed", "sparse value", "between", "beside isolated value", "transition", "outside"]


def two_proportion_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided p-value of the pooled two-proportion z-test."""
    pooled = (k1 + k2) / (n1 + n2)
    if pooled in (0.0, 1.0):
        return 1.0
    z = (k1 / n1 - k2 / n2) / math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return math.erfc(abs(z) / math.sqrt(2))


def sharp_change(a: tuple[int, int], b: tuple[int, int], rules: dict, min_support: bool = True,
                 significance: bool = True) -> bool:
    """Does the observed share change sharply between two recorded values? a, b = (positives, records).
    `min_support` and `significance` switch conditions 1 and 2 off, to compare with the prototype rule."""
    (ka, na), (kb, nb) = a, b
    if min_support and min(na, nb) < rules["min_support"]:
        return False
    if significance and two_proportion_p(ka, na, kb, nb) >= rules["transition_alpha"]:
        return False
    ra, rb = ka / na, kb / nb
    return abs(rb - ra) > rules["transition_rate_difference"] or (min(ra, rb) == 0 and max(ra, rb) > rules["transition_zero_vs"])


def value_table(x: pd.Series, y) -> pd.DataFrame:
    """Per recorded value: positives and records (private; never exported)."""
    t = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, int)}).groupby("x")["y"].agg(k="sum", n="size")
    return t.sort_index()


def lab_rules(x: pd.Series, y, rules: dict, min_support: bool = True, significance: bool = True,
              isolation: bool = True) -> dict:
    """Recorded values, gap statuses and isolated values for one lab feature."""
    t = value_table(x, y)
    v = t.index.to_numpy(float)
    kn = list(zip(t["k"].astype(int), t["n"].astype(int)))
    sharp = [sharp_change(kn[i], kn[i + 1], rules, min_support, significance) for i in range(len(v) - 1)]
    isolated = set()
    if isolation:
        for i in range(1, len(v) - 1):
            if sharp[i - 1] and sharp[i] and not sharp_change(kn[i - 1], kn[i + 1], rules, min_support, significance):
                isolated.add(i)
    gaps = []
    for i in range(len(v) - 1):
        if i in isolated or i + 1 in isolated:
            status = "beside isolated value"
        else:
            status = "transition" if sharp[i] else "between"
        gaps.append({"lo": float(v[i]), "hi": float(v[i + 1]), "status": status})
    return {
        "values": v.tolist(),
        "sparse_values": [float(v[i]) for i, (_, n) in enumerate(kn) if n < rules["min_support"]],
        "isolated_values": [float(v[i]) for i in sorted(isolated)],
        "gaps": gaps,
    }


def _window_status(values: np.ndarray, grid: np.ndarray, half: float, rules: dict) -> list[str]:
    s = np.sort(values)
    n = np.searchsorted(s, grid + half + 1e-9, side="right") - np.searchsorted(s, grid - half - 1e-9, side="left")
    return ["supported" if c >= rules["min_support"] else "sparse" if c >= rules["k_anonymity"] else "unsupported" for c in n]


def _runs(grid: np.ndarray, status: list[str], decimals: int) -> list[dict]:
    """Runs of grid values sharing a status other than "supported", as closed intervals."""
    out = []
    for x, st in zip(grid, status):
        x = round(float(x), decimals)
        if st == "supported":
            continue
        if out and out[-1]["status"] == st and out[-1]["_next"] == x:
            out[-1]["hi"] = x
        else:
            out.append({"lo": x, "hi": x, "status": st})
        out[-1]["_next"] = round(x + 10 ** -decimals if decimals else x + 1, decimals)
    for r in out:
        del r["_next"]
    return out


def _band(x, edges) -> int:
    """Index of the band [edges[i], edges[i+1]) holding x, clamped to the first and last band."""
    return int(min(max(np.searchsorted(edges, x, side="right") - 1, 0), len(edges) - 2))


def cell_index(layout: dict, age, bmi, glucose, hba1c, hypertension, heart_disease) -> int:
    """Fixed cell numbering: ((((age * BMI + bmi) * G + g) * H + h) * 2 + hypertension) * 2 + heart."""
    a = _band(age, layout["age_bands"])
    b = _band(bmi, layout["bmi_bands"])
    g = _band(glucose, [-math.inf, *layout["glucose_regimes"], math.inf])
    h = _band(hba1c, [-math.inf, *layout["hba1c_regimes"], math.inf])
    nb, ng, nh = len(layout["bmi_bands"]) - 1, len(layout["glucose_regimes"]) + 1, len(layout["hba1c_regimes"]) + 1
    return ((((a * nb + b) * ng + g) * nh + h) * 2 + int(hypertension)) * 2 + int(heart_disease)


def cell_counts(X: pd.DataFrame, layout: dict) -> pd.Series:
    """Training records per cell (private; never exported)."""
    idx = [cell_index(layout, *row) for row in
           X[["age", "bmi", GLUCOSE, HBA1C, "hypertension", "heart_disease"]].itertuples(index=False)]
    return pd.Series(idx).value_counts().sort_index()


def build_coverage(X_train: pd.DataFrame, y_train, rules: dict, form: dict) -> dict:
    """The coverage-v1 export. `form` is form.json's numeric section (input ranges and steps)."""
    layout = {k: rules[k] for k in ("age_bands", "bmi_bands", "glucose_regimes", "hba1c_regimes")}
    out = {"schema": SCHEMA, "source": "training partition only",
           "rules": {k: rules[k] for k in ("min_support", "k_anonymity", "transition_rate_difference",
                                           "transition_zero_vs", "transition_alpha", "age_window", "bmi_window")},
           "lab": {f: lab_rules(X_train[f], y_train, rules) for f in LAB}}
    dense = {}
    for f, half, step, dec in (("age", rules["age_window"], 1, 0), ("bmi", rules["bmi_window"], 0.1, 1)):
        lo, hi = form[f]["min"], form[f]["max"]
        grid = np.round(np.arange(math.floor(lo / step) * step, hi + step / 2, step), dec)
        grid = grid[(grid >= round(lo - step, dec))]
        dense[f] = {"grid_step": step, "window": half, "grid": [float(grid[0]), float(grid[-1])],
                    "runs": _runs(grid, _window_status(X_train[f].to_numpy(float), grid, half, rules), dec)}
    out["dense"] = dense
    counts = cell_counts(X_train, layout)
    n_cells = (len(layout["age_bands"]) - 1) * (len(layout["bmi_bands"]) - 1) * (len(layout["glucose_regimes"]) + 1) \
        * (len(layout["hba1c_regimes"]) + 1) * 4
    out["combinations"] = {"layout": layout, "cells": n_cells,
                           "well_represented": [int(i) for i in counts[counts >= rules["k_anonymity"]].index]}
    out["pairs"] = {"key": "canonical HbA1c|blood glucose (shortest round-trip decimals, exact match)",
                    "small_count": f"<{SMALL_COUNT}", "counts": pair_counts(X_train)}
    return out


def canonical_value(x) -> str:
    """Shortest round-trip decimal string of a float, without a trailing ".0": 140.0 -> "140", 6.6 -> "6.6".
    The same string as JavaScript's String(x) for every value the form can produce (no exponent form)."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"not a finite laboratory value: {x!r}")
    r = repr(x)
    if "e" in r or "E" in r:
        raise ValueError(f"laboratory value outside the canonical decimal range: {r}")
    return r[:-2] if r.endswith(".0") else r


def pair_key(hba1c, glucose) -> str:
    return f"{canonical_value(hba1c)}|{canonical_value(glucose)}"


SMALL_COUNT = 10


def pair_counts(X: pd.DataFrame) -> dict:
    """Training records per exact (HbA1c, glucose) pair, sorted by HbA1c then glucose. Counts below 10 are "<10"."""
    t = X.groupby([HBA1C, GLUCOSE]).size().sort_index()
    return {pair_key(h, g): (int(n) if n >= SMALL_COUNT else f"<{SMALL_COUNT}") for (h, g), n in t.items() if n > 0}


def pair_status(cov: dict, hba1c: float, glucose: float) -> dict:
    """Exact joint support of the two laboratory values (no tolerance, no rounding)."""
    recorded = lambda f, x: canonical_value(x) in {canonical_value(v) for v in cov["lab"][f]["values"]}
    count = cov["pairs"]["counts"].get(pair_key(hba1c, glucose))
    return {"hba1c_recorded": recorded(HBA1C, hba1c), "glucose_recorded": recorded(GLUCOSE, glucose),
            "recorded_together": count is not None, "records": count}


def _dense_status(cov: dict, f: str, x: float) -> str:
    d = cov["dense"][f]
    step = d["grid_step"]
    g = round(min(max(round(x / step) * step, d["grid"][0]), d["grid"][1]), 1)
    for r in d["runs"]:
        if r["lo"] - 1e-9 <= g <= r["hi"] + 1e-9:
            return r["status"]
    return "supported"


def lab_status(cov: dict, f: str, x: float) -> dict:
    lab = cov["lab"][f]
    v = lab["values"]
    # Exact-value membership (I5B correction U3): a value counts as recorded only when it equals a recorded
    # training value, the same rule as pair_status. No tolerance, no rounding: any other value inside the
    # recorded range falls in the gap between its two neighbouring recorded values.
    for value in v:
        if x == value:
            return {"status": "sparse value" if value in lab["sparse_values"] else "observed",
                    "isolated": value in lab["isolated_values"]}
    if x < v[0] or x > v[-1]:
        return {"status": "outside"}
    gap = next(g for g in lab["gaps"] if g["lo"] < x < g["hi"])
    return {"status": gap["status"], "lo": gap["lo"], "hi": gap["hi"]}


def assess(cov: dict, x) -> dict:
    """Reference evaluator: the coverage status of one encoded input vector (FEATURES order)."""
    x = dict(zip(FEATURES, np.asarray(x, float).tolist()))
    cell = cell_index(cov["combinations"]["layout"], x["age"], x["bmi"], x[GLUCOSE], x[HBA1C],
                      x["hypertension"], x["heart_disease"])
    return {
        GLUCOSE: lab_status(cov, GLUCOSE, x[GLUCOSE]),
        HBA1C: lab_status(cov, HBA1C, x[HBA1C]),
        "age": _dense_status(cov, "age", x["age"]),
        "bmi": _dense_status(cov, "bmi", x["bmi"]),
        "combination": "well represented" if cell in set(cov["combinations"]["well_represented"]) else "poorly represented",
        "pair": pair_status(cov, x[HBA1C], x[GLUCOSE]),
    }
