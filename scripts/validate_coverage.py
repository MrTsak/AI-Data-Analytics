"""Validate the coverage transition rule (analysis/coverage.py) on the training partition.

Needs the original dataset. Uses the training partition only; the test partition is never read.
Writes reproducibility/coverage_validation.json, which holds flag frequencies and rule outcomes only:
no records, no per-cell counts and no per-value record counts.

Four rule variants are compared on the same resamples:

* prototype: the planning prototype (shares differ by > 20 points, or 0 against > 5%), no other condition;
* + minimum support: both recorded values need at least min_support training records;
* + significance: and a two-proportion z-test with p < transition_alpha;
* final: all of the above plus the isolated-value condition.

Resamples:

* the 15 training folds of the frozen cross-validation (RepeatedStratifiedKFold 5 x 3, seed 2026);
* 200 bootstrap resamples of the training partition (seed 7);
* 200 random subsamples at 2% and at 5% of the training partition (seeds 11 and 12), where most recorded
  values have fewer than min_support records, to test whether sparse values create flags.

    python -m scripts.validate_coverage
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.config import load_config  # noqa: E402
from analysis.coverage import LAB, lab_rules  # noqa: E402
from analysis.data import load_dataset  # noqa: E402
from analysis.models import split  # noqa: E402

OUT = ROOT / "reproducibility" / "coverage_validation.json"
VARIANTS = {
    "prototype": dict(min_support=False, significance=False, isolation=False),
    "prototype + minimum support": dict(min_support=True, significance=False, isolation=False),
    "prototype + minimum support + significance": dict(min_support=True, significance=True, isolation=False),
    "final (adds the isolated-value condition)": dict(min_support=True, significance=True, isolation=True),
}


def flags(x, y, rules, variant) -> dict:
    r = lab_rules(x, y, rules, **VARIANTS[variant])
    return {"transitions": {(g["lo"], g["hi"]) for g in r["gaps"] if g["status"] == "transition"},
            "isolated": set(r["isolated_values"])}


def frequencies(samples, X, y, rules) -> dict:
    out = {}
    for f in LAB:
        out[f] = {}
        for variant in VARIANTS:
            count, iso = {}, {}
            for idx in samples:
                fl = flags(X[f].to_numpy()[idx], y[idx], rules, variant)
                for gap in fl["transitions"]:
                    count[gap] = count.get(gap, 0) + 1
                for v in fl["isolated"]:
                    iso[v] = iso.get(v, 0) + 1
            out[f][variant] = {
                "transition_gaps": {f"{lo:g}-{hi:g}": round(c / len(samples), 3) for (lo, hi), c in sorted(count.items())},
                "isolated_values": {f"{v:g}": round(c / len(samples), 3) for v, c in sorted(iso.items())},
            }
    return out


def main() -> dict:
    cfg = load_config()
    rules = cfg["coverage"]
    ds = load_dataset(ROOT / cfg["dataset"]["file"])
    X_raw, _, y_train, _, fill = split(ds, cfg)
    X = X_raw.fillna(fill).reset_index(drop=True)
    y = y_train.to_numpy()
    full = {f: {v: {"transition_gaps": [f"{g['lo']:g}-{g['hi']:g}" for g in lab_rules(X[f], y, rules, **VARIANTS[v])["gaps"]
                                         if g["status"] == "transition"],
                    "isolated_values": [f"{i:g}" for i in lab_rules(X[f], y, rules, **VARIANTS[v])["isolated_values"]]}
                for v in VARIANTS} for f in LAB}
    from sklearn.model_selection import RepeatedStratifiedKFold
    cv = cfg["cross_validation"]
    folds = [a for a, _ in RepeatedStratifiedKFold(n_splits=cv["n_splits"], n_repeats=cv["n_repeats"],
                                                  random_state=cv["random_state"]).split(X, y)]
    rng = np.random.default_rng(7)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(200)]
    subs = {}
    for share, seed in ((0.02, 11), (0.05, 12)):
        r = np.random.default_rng(seed)
        subs[f"{share:.0%} subsamples (200)"] = [r.choice(len(y), int(share * len(y)), replace=False) for _ in range(200)]
    report = {
        "about": __doc__.split("\n\n")[0],
        "rules": {k: rules[k] for k in ("min_support", "transition_rate_difference", "transition_zero_vs", "transition_alpha")},
        "training_records": int(len(y)),
        "full_training_partition": full,
        "frequency_flagged": {
            "cross-validation training folds (15)": frequencies(folds, X, y, rules),
            "bootstrap resamples (200)": frequencies(boots, X, y, rules),
            **{k: frequencies(v, X, y, rules) for k, v in subs.items()},
        },
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    r = main()
    print(json.dumps(r["full_training_partition"], indent=1))
    print(f"Wrote {OUT.relative_to(ROOT)}")
