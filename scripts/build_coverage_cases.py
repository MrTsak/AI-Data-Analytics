"""Regenerate tests/fixtures/coverage_cases.json: the reference coverage status (analysis.coverage.assess)
of many input profiles, for the JavaScript port in web/js/coverage.js. Reads only the published aggregate
web/data/coverage.json, so it needs no dataset and contains no record.

    python -m scripts.build_coverage_cases
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.coverage import GLUCOSE, HBA1C, assess  # noqa: E402
from analysis.data import FEATURES, encode_patient  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "coverage_cases.json"
BASE = dict(gender="Female", age=42.0, bmi=26.5, hypertension=0, heart_disease=0, smoking_history="No Info",
            HbA1c_level=5.7, blood_glucose_level=140.0)


def profiles() -> list[dict]:
    out = []
    # Every value the form can produce for one input at a time, around the default profile.
    out += [{**BASE, GLUCOSE: float(v)} for v in range(80, 301)]
    out += [{**BASE, HBA1C: round(3.5 + i / 10, 1)} for i in range(56)]
    out += [{**BASE, "bmi": round(10.0 + i / 10, 1)} for i in range(858)]
    out += [{**BASE, "age": float(a)} for a in range(0, 81)]
    # Values typed between steps, and halves (Python rounds them to even).
    out += [{**BASE, "age": a + 0.5} for a in range(0, 80, 7)] + [{**BASE, "bmi": b} for b in (26.45, 26.55, 59.05, 59.15, 60.45, 12.35)]
    out += [{**BASE, GLUCOSE: g} for g in (155.5, 157.9, 158.0000000001, 200.5, 219.99)] + [{**BASE, HBA1C: h} for h in (5.65, 6.75, 6.61)]
    # Values immediately beside recorded values, inside the former 1e-9 matching tolerance (I5B correction U3):
    # exact-value membership puts each of them in the gap beside the recorded value, never on it.
    near = (1e-12, 1e-10, 5e-10, 9e-10)
    out += [{**BASE, GLUCOSE: g + s * d} for g in (80.0, 140.0, 158.0, 300.0) for d in near for s in (-1, 1)]
    out += [{**BASE, HBA1C: h + s * d} for h in (3.5, 5.7, 6.6, 9.0) for d in near for s in (-1, 1)]
    out += [{**BASE, GLUCOSE: 158.0 + d, HBA1C: 6.6 - d} for d in near]
    # Random profiles across all inputs, for the combination cells.
    rng = np.random.default_rng(11)
    for _ in range(1000):
        out.append({**BASE, "age": float(rng.integers(0, 81)), "bmi": round(float(rng.uniform(10, 95.7)), 1),
                    GLUCOSE: float(rng.integers(80, 301)), HBA1C: round(float(rng.uniform(3.5, 9.0)), 1),
                    "hypertension": int(rng.integers(0, 2)), "heart_disease": int(rng.integers(0, 2))})
    return out


def build() -> dict:
    cov = json.loads((ROOT / "web" / "data" / "coverage.json").read_text())
    cases = []
    for p in profiles():
        x = encode_patient(p)[FEATURES].to_numpy(float)[0]
        a = assess(cov, x)
        inp = {k: p[k] for k in ("age", "bmi", GLUCOSE, HBA1C, "hypertension", "heart_disease")}
        cases.append({"input": inp, "expected": a})
    return {"note": "Reference statuses from analysis.coverage.assess on web/data/coverage.json; synthetic inputs only.",
            "cases": cases}


def main() -> None:
    OUT.write_text(json.dumps(build(), separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
