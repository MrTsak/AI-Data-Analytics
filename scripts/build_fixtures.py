"""Regenerate the model-specific test fixtures from the frozen pipeline (needs the original dataset).

* tests/fixtures/model_scenarios.json: the four reported scenarios and their threshold-adjacent
  neighbours, with scikit-learn's outputs for the three published models, the historical depth-7 forest
  (rf_depth7) that the scenarios were originally reported on, and facts about the published forest.
* tests/fixtures/parity_extended.json: 3,277 synthetic inputs (no dataset record) with each model's
  scikit-learn output, for Python and JavaScript parity tests. The inputs are generated exactly as in
  experiments/2026-12-optimisation/scripts/16_parity_inputs.py: 3,000 random patients over the full input
  ranges, Scenario A swept over glucose 80-300 and Scenario B over HbA1c 3.5-9.0.

Expected values come from the fitted scikit-learn objects, not from the JSON exports, so the parity tests
check each export and its evaluator together. The values are recorded, not tuned.

    python -m scripts.build_fixtures
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.config import load_config  # noqa: E402
from analysis.data import FEATURES, encode_patient, load_dataset  # noqa: E402
from analysis.models import MODEL_KEYS, fit_forest, make_historical_rf, train_models  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
GLUCOSE, HBA1C = "blood_glucose_level", "HbA1c_level"
SMOKING = ["No Info", "never", "former", "current", "not current", "ever"]


def _patient(**kw) -> dict:
    base = dict(gender="Female", age=42.0, bmi=27.3, hypertension=0, heart_disease=0,
                smoking_history="No Info", HbA1c_level=5.5, blood_glucose_level=138.0)
    base.update(kw)
    return base


SCENARIO_A = _patient(blood_glucose_level=210.0)
SCENARIO_B = _patient(age=51.0, bmi=31.9, blood_glucose_level=210.0, HbA1c_level=6.7)
GRIDS = {GLUCOSE: np.arange(80, 300.001, 1.0), HBA1C: np.round(np.arange(3.5, 9.0001, 0.1), 1)}


def _vec(p: dict) -> np.ndarray:
    return encode_patient(p).astype(float).to_numpy()[0]


def parity_inputs() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    pts = [_patient(gender=rng.choice(["Female", "Male"]), age=float(rng.uniform(0.08, 80)), bmi=float(rng.uniform(10.01, 95.69)),
                    hypertension=int(rng.integers(0, 2)), heart_disease=int(rng.integers(0, 2)),
                    smoking_history=str(rng.choice(SMOKING)), HbA1c_level=float(rng.uniform(3.5, 9.0)),
                    blood_glucose_level=float(rng.uniform(80, 300))) for _ in range(3000)]
    X = pd.DataFrame([_vec(p) for p in pts], columns=FEATURES)
    for pat, f in ((SCENARIO_A, GLUCOSE), (SCENARIO_B, HBA1C)):
        Z = np.tile(_vec(pat), (len(GRIDS[f]), 1))
        Z[:, FEATURES.index(f)] = GRIDS[f]
        X = pd.concat([X, pd.DataFrame(Z, columns=FEATURES)], ignore_index=True)
    return X


def _leaves(forest, x) -> np.ndarray:
    return forest.apply(pd.DataFrame([x], columns=FEATURES))[0]


def forest_facts(forest, cases) -> dict:
    """Thresholds near the reported values and how many trees change leaf between reported inputs."""
    g, h = FEATURES.index(GLUCOSE), FEATURES.index(HBA1C)
    thresholds = {GLUCOSE: set(), HBA1C: set()}
    for est in forest.estimators_:
        t = est.tree_
        for f, thr in zip(t.feature, t.threshold):
            if f == g:
                thresholds[GLUCOSE].add(float(thr))
            elif f == h:
                thresholds[HBA1C].add(float(thr))
    trees_with = {
        "glucose_210": sum(any(f == g and thr == 210.0 for f, thr in zip(e.tree_.feature, e.tree_.threshold)) for e in forest.estimators_),
        "hba1c_6.7": sum(any(f == h and abs(thr - 6.7) < 1e-6 for f, thr in zip(e.tree_.feature, e.tree_.threshold)) for e in forest.estimators_),
    }
    at = {(c["input"][HBA1C], c["input"][GLUCOSE]): np.array(c["features"]) for c in cases}
    changed = lambda a, b: int((_leaves(forest, at[a]) != _leaves(forest, at[b])).sum())
    return {
        "trees": len(forest.estimators_),
        "glucose_thresholds_195_to_225": sorted(t for t in thresholds[GLUCOSE] if 195 <= t <= 225),
        "hba1c_thresholds_6.5_to_7.0": sorted(t for t in thresholds[HBA1C] if 6.5 <= t <= 7.0),
        "trees_splitting_at": trees_with,
        "trees_changing_leaf": {"HbA1c 6.0, glucose 210 -> 211": changed((6.0, 210), (6.0, 211)),
                                "HbA1c 6.7 -> 6.8, glucose 210": changed((6.7, 210), (6.8, 210))},
    }


def main() -> None:
    cfg = load_config()
    ds = load_dataset(ROOT / cfg["dataset"]["file"])
    res = train_models(ds, include_gam=True, lr_export=json.loads((ROOT / "web" / "data" / "model_lr.json").read_text()), cfg=cfg)
    old = fit_forest(make_historical_rf(cfg), res.X_train, res.y_train)
    models = {MODEL_KEYS[n]: m for n, m in res.models().items()}

    path = FIXTURES / "model_scenarios.json"
    prev = json.loads(path.read_text())
    cases = []
    X = pd.DataFrame([c["features"] for c in prev["cases"]], columns=FEATURES)
    pred = {k: m.predict_proba(X)[:, 1] for k, m in models.items()}
    pred["rf_depth7"] = old.predict_proba(X)[:, 1]
    for i, c in enumerate(prev["cases"]):
        case = {"input": c["input"], "features": c["features"], **{k: float(v[i]) for k, v in pred.items()}}
        # The historical forest's values were recorded when it was published (under "rf" before the
        # three-model phase). Keep the recorded values; the refit must reproduce them.
        recorded = c.get("rf_depth7", c["rf"] if "gam" not in c else None)
        if recorded is not None:
            if abs(recorded - case["rf_depth7"]) > 1e-12:
                raise SystemExit(f"historical forest no longer reproduces case {i}: {case['rf_depth7']!r} != {recorded!r}")
            case["rf_depth7"] = recorded
        if "reported" in c:
            case["reported"] = c["reported"]
        cases.append(case)
    fixture = {
        "about": ("Reference predictions for the reported scenarios, written by scripts/build_fixtures.py. lr, rf and gam are "
                  "scikit-learn predict_proba class-1 probabilities of the published models (web/data/model_lr.json, "
                  "model_rf.json, model_gam.json). rf_depth7 is the forest published before the three-model phase, on which the "
                  "scenarios were reported ('reported' holds the percentages the page showed then). rf_facts describes the "
                  "published forest; rf_depth7_facts the historical one. The values are recorded, not tuned: regenerate them "
                  "with the script, never by hand."),
        "features": FEATURES,
        "cases": cases,
        "rf_facts": forest_facts(res.rf, cases),
        "rf_depth7_facts": forest_facts(old, cases),
    }
    path.write_text(json.dumps(fixture, indent=1) + "\n")

    Xp = parity_inputs()
    parity = {
        "about": ("Synthetic inputs (no dataset record) with scikit-learn outputs of the three published models, written by "
                  "scripts/build_fixtures.py. Rows 0-2999: random patients over the full input ranges; 3000-3220: Scenario A, "
                  "glucose 80-300 in steps of 1; 3221-3276: Scenario B, HbA1c 3.5-9.0 in steps of 0.1."),
        "features": FEATURES,
        "x": Xp.to_numpy().tolist(),
        **{k: m.predict_proba(Xp)[:, 1].tolist() for k, m in models.items()},
    }
    (FIXTURES / "parity_extended.json").write_text(json.dumps(parity, separators=(",", ":")) + "\n")
    print(f"Wrote {path.relative_to(ROOT)} ({len(cases)} cases) and tests/fixtures/parity_extended.json ({len(Xp)} inputs)")


if __name__ == "__main__":
    main()
