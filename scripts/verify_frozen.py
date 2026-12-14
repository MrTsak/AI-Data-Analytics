"""Verify, from the raw dataset, that the published models and metrics are the frozen ones.

Needs the original dataset at data/sample.csv. Reads it, refits in memory and compares; it never writes
to web/data/. It writes two aggregate reports (no records, no per-cell counts):

* reproducibility/verification.json: every check, its result and the library versions used;
* reproducibility/historical_rf_depth7.json: the evaluation of the forest published before the
  three-model phase, kept as a documented baseline.

Exit status 1 if any check fails.

    python -m scripts.verify_frozen
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.config import load_config, sha256_file  # noqa: E402
from analysis.data import FEATURES, load_dataset  # noqa: E402
from analysis.evaluation import bootstrap, evaluate, sensitivity  # noqa: E402
from analysis.exported import PREDICTORS  # noqa: E402
from analysis.models import (ALL_MODELS, GAM_NAME, LR_NAME, MODEL_KEYS, RF_NAME, fit_forest,  # noqa: E402
                             make_historical_rf, make_lr, train_models)
from scripts.build_fixtures import parity_inputs  # noqa: E402
from scripts.export_web import _versions, export_lr, export_rf  # noqa: E402

WEB = ROOT / "web" / "data"
REPORT = ROOT / "reproducibility" / "verification.json"
HISTORICAL = ROOT / "reproducibility" / "historical_rf_depth7.json"
EXPERIMENT_KEYS = {"auc": "auc", "pr_auc": "pr_auc", "brier": "brier", "log_loss": "logloss", "ece": "ece10q",
                   "recall": "recall", "precision": "precision", "f1": "f1", "accuracy": "accuracy"}
CANDIDATE = {LR_NAME: "lr_prod", RF_NAME: "rf_opt", GAM_NAME: "gam_ramp"}


def _dump(o) -> str:
    return json.dumps(o, separators=(",", ":"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> bool:
    cfg = load_config()  # checks the model settings against the frozen record first
    checks = []

    def check(name, ok, **detail):
        checks.append({"check": name, "passed": bool(ok), **detail})
        print(("PASS " if ok else "FAIL ") + name, json.dumps(detail, default=str)[:200])

    data = ROOT / cfg["dataset"]["file"]
    check("frozen configuration matches the experiment record", True,
          selection_rules=cfg["experiment"]["selection_rules_sha256"], frozen_candidates=cfg["experiment"]["frozen_candidates_sha256"])
    check("dataset hash", sha256_file(data) == cfg["dataset"]["sha256"], sha256=sha256_file(data))
    ds = load_dataset(data)
    check("cleaned rows", len(ds.raw) == cfg["dataset"]["rows_clean"] and ds.n_original == cfg["dataset"]["rows_original"],
          rows=len(ds.raw), original=ds.n_original)

    lr_json = json.loads((WEB / "model_lr.json").read_text())
    res = train_models(ds, include_gam=True, lr_export=lr_json, cfg=cfg)
    s = cfg["split"]
    check("train/test partition", (len(res.X_train), len(res.X_test), int(res.y_train.sum()), int(res.y_test.sum()))
          == (s["rows_train"], s["rows_test"], s["positives_train"], s["positives_test"]),
          train=len(res.X_train), test=len(res.X_test))

    from sklearn.model_selection import RepeatedStratifiedKFold
    cv = cfg["cross_validation"]
    folds = [(a.tolist(), b.tolist()) for a, b in RepeatedStratifiedKFold(
        n_splits=cv["n_splits"], n_repeats=cv["n_repeats"], random_state=cv["random_state"]).split(res.X_train, res.y_train)]
    got = _sha(json.dumps(folds))
    check("cross-validation folds", got == cv["folds_sha256"], sha256=got, folds=len(folds))

    knots = {f: res.gam.knots_[f] for f in cfg["models"]["gam"]["structure"]["lab_knots_expected"]}
    check("GAM knots from the training partition match the frozen configuration",
          knots == cfg["models"]["gam"]["structure"]["lab_knots_expected"])
    full = {f: np.sort(ds.raw[f].unique()).astype(float).tolist() for f in knots}
    check("training-partition knots equal the full-dataset knots the experiment used", full == knots)
    check("GAM optimiser converged", res.gam.converged_, iterations=res.gam.n_iter_)

    rf_text, gam_text = _dump(export_rf(res)), _dump(res.gam.export())
    for key, text, name in (("rf", rf_text, "model_rf.json"), ("gam", gam_text, "model_gam.json")):
        check(f"{name}: refit is byte-identical to the frozen experimental export",
              _sha(text) == cfg["models"][key]["export_sha256"], sha256=_sha(text))
        check(f"{name}: published file is the refit", (WEB / name).read_text() == text)

    check("model_lr.json: published file is the frozen model", sha256_file(WEB / "model_lr.json") == cfg["models"]["lr"]["export_sha256"])
    refit = make_lr(cfg).fit(res.X_train, res.y_train)
    ref = export_lr(type("R", (), {"lr": refit})())
    diff = max(float(np.max(np.abs(np.array(ref[k]) - np.array(lr_json[k])))) for k in ("mean", "scale", "coef"))
    diff = max(diff, abs(ref["intercept"] - lr_json["intercept"]))
    pdiff = float(np.max(np.abs(refit.predict_proba(res.X_test)[:, 1] - res.probs[LR_NAME])))
    check("Logistic Regression refit agrees with the frozen model (informational; never written)",
          diff < 1e-12 and pdiff < 1e-12, max_parameter_difference=diff, max_test_probability_difference=pdiff)

    # Metrics: published models.json, and the frozen held-out record of the experiment.
    published = json.loads((WEB / "models.json").read_text())
    holdout = json.loads((ROOT / cfg["experiment"]["folder"] / "results" / "holdout.json").read_text())["results"]
    worst_pub = worst_exp = 0.0
    for name in ALL_MODELS:
        m = res.metrics[name]
        for k in EXPERIMENT_KEYS:
            worst_pub = max(worst_pub, abs(round(m[k], 6) - published["metrics"][name][k]))
            worst_exp = max(worst_exp, abs(m[k] - holdout[CANDIDATE[name]]["point"][EXPERIMENT_KEYS[k]]))
        if m["confusion"] != published["metrics"][name]["confusion"]:
            worst_pub = float("inf")
    check("published metrics equal a fresh evaluation", worst_pub == 0.0, max_difference=worst_pub)
    check("metrics equal the experiment's held-out record", worst_exp < 1e-12, max_difference=worst_exp)
    boot = bootstrap(res.y_test, res.probs, cfg["evaluation"]["bootstrap"]["resamples"], cfg["evaluation"]["bootstrap"]["seed"])
    worst_ci = max(abs(boot["ci95"][n][k][i] - holdout[CANDIDATE[n]]["ci95"][EXPERIMENT_KEYS[k]][i])
                   for n in ALL_MODELS for k in EXPERIMENT_KEYS for i in (0, 1))
    check("bootstrap intervals equal the experiment's held-out record", worst_ci < 1e-12, max_difference=worst_ci)

    # Exports against scikit-learn, on every test row and the extended synthetic inputs.
    exports = {"lr": lr_json, "rf": json.loads(rf_text), "gam": json.loads(gam_text)}
    Xp = parity_inputs()
    for name, model in res.models().items():
        key = MODEL_KEYS[name]
        for label, X in (("test partition", res.X_test), ("3,277 synthetic inputs", Xp)):
            d = float(np.max(np.abs(PREDICTORS[key](exports[key], X.to_numpy(float)) - model.predict_proba(X)[:, 1])))
            check(f"{key} export reproduces scikit-learn on the {label}", d < 1e-9, max_difference=d)
    fixture = json.loads((ROOT / "tests" / "fixtures" / "parity_extended.json").read_text())
    same = np.array_equal(np.array(fixture["x"]), Xp.to_numpy()) and all(
        float(np.max(np.abs(np.array(fixture[MODEL_KEYS[n]]) - m.predict_proba(Xp)[:, 1]))) < 1e-12 for n, m in res.models().items())
    check("tests/fixtures/parity_extended.json is current", same)

    # GAM monotonicity in glucose and HbA1c over a dense grid, for every synthetic random patient.
    g, h = FEATURES.index("blood_glucose_level"), FEATURES.index("HbA1c_level")
    worst = 0.0
    for idx, grid in ((g, np.linspace(70, 310, 481)), (h, np.linspace(3.0, 9.5, 651))):
        for base in Xp.to_numpy()[:300]:
            Z = np.tile(base, (len(grid), 1))
            Z[:, idx] = grid
            p = PREDICTORS["gam"](exports["gam"], Z)
            worst = min(worst, float(np.min(np.diff(p))))
    slopes = [c for t in exports["gam"]["terms"] if t["feature"] in ("blood_glucose_level", "HbA1c_level") for c in t["coef"]]
    check("GAM glucose and HbA1c segment slopes are all non-negative (monotone by construction)",
          min(slopes) >= 0, smallest_slope=min(slopes), segments=len(slopes))
    # Numerically, equal logits can differ in the last bit after the matrix product (about 1e-15).
    check("GAM never decreases as glucose or HbA1c rises (300 profiles, dense grids; tolerance 1e-12)",
          worst >= -1e-12, most_negative_step=worst)

    # Historical baseline: the forest published before the three-model phase.
    old = fit_forest(make_historical_rf(cfg), res.X_train, res.y_train)
    old_text = _dump(export_rf(type("R", (), {"rf": old})()))
    check("historical depth-7 forest still reproduces its published export",
          _sha(old_text) == cfg["historical_baseline"]["rf_depth7"]["export_sha256"], sha256=_sha(old_text))
    p_old = old.predict_proba(res.X_test)[:, 1]
    hist_eval = evaluate(res.y_test, p_old)
    hist_boot = bootstrap(res.y_test, {"Random Forest (depth 7, historical)": p_old}, cfg["evaluation"]["bootstrap"]["resamples"],
                          cfg["evaluation"]["bootstrap"]["seed"])
    from scripts.export_web import SENSITIVITY_GRIDS, SENSITIVITY_PROFILES, _predictor
    from analysis.data import encode_patient
    sens = {p: {f: sensitivity(_predictor(old), encode_patient(pat).astype(float).to_numpy()[0], FEATURES.index(f), grid,
                               observed=np.sort(res.X_train[f].unique())) for f, grid in SENSITIVITY_GRIDS.items()}
            for p, pat in SENSITIVITY_PROFILES.items()}
    HISTORICAL.parent.mkdir(exist_ok=True)
    HISTORICAL.write_text(json.dumps({
        "about": "Forest published until the three-model phase (web/data/model_rf.json on master at 7095b72), refitted from the "
                 "frozen split and evaluated with analysis/evaluation.py. A documented baseline only: it is no longer published.",
        "params": cfg["historical_baseline"]["rf_depth7"]["params"],
        "export_sha256": _sha(old_text), "export_bytes": len(old_text),
        "metrics": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in hist_eval.items() if k not in ("roc", "pr", "calibration")},
        "bootstrap_ci95": {k: [round(a, 6), round(b, 6)] for k, (a, b) in hist_boot["ci95"]["Random Forest (depth 7, historical)"].items()},
        "sensitivity": sens,
    }, indent=1, default=float) + "\n")

    REPORT.write_text(json.dumps({
        "about": "Written by scripts/verify_frozen.py. Aggregate checks only; no records.",
        "all_passed": all(c["passed"] for c in checks), "versions": _versions(), "checks": checks,
    }, indent=1, default=float) + "\n")
    print(f"{sum(c['passed'] for c in checks)}/{len(checks)} checks passed; wrote {REPORT.relative_to(ROOT)}")
    return all(c["passed"] for c in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
