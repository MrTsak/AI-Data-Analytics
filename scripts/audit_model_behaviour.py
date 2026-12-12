"""Aggregate evidence behind the README's "Model behaviour and dataset audit" section.

Needs the original dataset at data/sample.csv. Prints counts, rates and scores only, never
individual records. It reads the data and trains in memory; it writes nothing and does not
change the published exports in web/data/.

The README section describes the depth-7 forest published before the three-model phase, so the
default output audits that historical forest with the published Logistic Regression. --published
audits the forest published now (config/pipeline.json).

    python -m scripts.audit_model_behaviour [--published]
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.data import DEFAULT_PATH, load_dataset  # noqa: E402
from analysis.models import fit_forest, make_historical_rf, train_models  # noqa: E402

# The first observed values above the forest's shared thresholds (210 and 6.7).
RULE_GLUCOSE, RULE_HBA1C = 220, 6.8
# Below these, no record in the dataset is labelled as having diabetes.
FLOOR_GLUCOSE, FLOOR_HBA1C = 126, 5.7


def rule(X):
    return ((X["blood_glucose_level"] >= RULE_GLUCOSE) | (X["HbA1c_level"] >= RULE_HBA1C)).to_numpy()


def audit(ds, res, cv=True) -> dict:
    raw, y = ds.raw, ds.y.to_numpy()
    g, h = raw["blood_glucose_level"], raw["HbA1c_level"]
    upper = rule(raw)
    floor = ((g < FLOOR_GLUCOSE) | (h < FLOOR_HBA1C)).to_numpy()
    middle = ~upper & ~floor
    out = {
        "records": len(raw),
        "glucose_values": sorted(float(v) for v in g.unique()),
        "hba1c_values": sorted(float(v) for v in h.unique()),
        "records_glucose_between_200_and_220": int(((g > 200) & (g < 220)).sum()),
        "records_hba1c_between_6.6_and_6.8": int(((h > 6.6) & (h < 6.8)).sum()),
        "glucose_at_least_220": [int(y[(g >= 220).to_numpy()].sum()), int((g >= 220).sum())],
        "hba1c_at_least_6.8": [int(y[(h >= 6.8).to_numpy()].sum()), int((h >= 6.8).sum())],
        "either_rule": [int(y[upper].sum()), int(upper.sum())],
        "below_floor": [int(y[floor].sum()), int(floor.sum())],
        "middle": [int(y[middle].sum()), int(middle.sum())],
        "middle_cell_rates": [round(float(r), 3) for r in raw[middle].groupby(["HbA1c_level", "blood_glucose_level"])["diabetes"].mean()],
    }
    X_test, y_test = res.X_test, res.y_test.to_numpy()
    r = rule(X_test).astype(int)
    out["rule_confusion_test"] = confusion_matrix(y_test, r).tolist()
    out["rf_matches_rule_on_test"] = int((res.rf.predict(X_test) == r).sum())
    out["test_records"] = len(X_test)
    out["rule_auc_test"] = round(roc_auc_score(y_test, r), 4)
    outside = r == 0
    prior = float(res.y_test.mean())
    for name, model in (("rf", res.rf), ("lr", res.lr)):
        p = model.predict_proba(X_test)[:, 1]
        out[f"{name}_auc_outside_rule"] = round(roc_auc_score(y_test[outside], p[outside]), 4)
        out[f"{name}_brier"] = round(brier_score_loss(y_test, p), 4)
        out[f"{name}_log_loss"] = round(log_loss(y_test, p), 4)
        out[f"{name}_mean_predicted"] = round(float(p.mean()), 4)
        out[f"{name}_inside_rule_mean_min"] = [round(float(p[~outside].mean()), 4), round(float(p[~outside].min()), 4)]
    out["base_rate_brier"] = round(brier_score_loss(y_test, np.full(len(y_test), prior)), 4)
    out["base_rate_log_loss"] = round(log_loss(y_test, np.full(len(y_test), prior)), 4)
    out["observed_rate_test"] = round(prior, 4)
    if cv:
        X_train = res.X_train_raw.fillna(res.fill_values)
        y_train = ds.y.loc[X_train.index]
        folds = StratifiedKFold(5, shuffle=True, random_state=0)
        for name, model in (("rf", res.rf), ("lr", res.lr)):
            s = cross_val_score(clone(model), X_train, y_train, cv=folds, scoring="roc_auc", n_jobs=-1)
            out[f"{name}_cv_auc"] = [round(float(s.mean()), 4), round(float(s.std()), 4)]
    return out


def main():
    from dataclasses import replace

    ds = load_dataset(DEFAULT_PATH)
    lr = json.loads((ROOT / "web" / "data" / "model_lr.json").read_text())
    res = train_models(ds, lr_export=lr)
    if "--published" not in sys.argv:
        res = replace(res, rf=fit_forest(make_historical_rf(), res.X_train, res.y_train))
    print(json.dumps(audit(ds, res), indent=1))


if __name__ == "__main__":
    main()
