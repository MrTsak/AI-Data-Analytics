"""Smooth / transparent monotone additive models (rules: results/selection_rules.json).
Both are monotone non-decreasing in glucose and HbA1c by construction and additive in the logit, so neither can
create a peak or dip inside a lab-value gap. What they do inside a gap is an assumption: a straight line in the
logit between the two learned end points (ramp GAM) or the smoothest monotone cubic the penalty allows (spline GAM)."""
import json, time
from lib import *
from models_exp import MonoRampGAM, MonoSplineGAM, ramp_gam_from_json, bspline_gam_from_json

s1 = {}
for lam in [3e-6, 1e-5, 3e-5, 1e-4]:
    t0 = time.time(); k = f"rampgam lam={lam}"; s1[k] = dict(kind="ramp", lam=lam, summary=summarize(cv_eval(lambda: MonoRampGAM(lam), fold_ids=range(5))))
    print(f"{k:30s} logloss {s1[k]['summary']['logloss']['mean']:.5f} auc {s1[k]['summary']['auc']['mean']:.4f} {time.time()-t0:.0f}s", flush=True)
for lam in [0.3, 1.0, 3.0, 10.0]:
    t0 = time.time(); k = f"splinegam lam={lam}"; s1[k] = dict(kind="spline", lam=lam, summary=summarize(cv_eval(lambda: MonoSplineGAM(lam), fold_ids=range(5))))
    print(f"{k:30s} logloss {s1[k]['summary']['logloss']['mean']:.5f} auc {s1[k]['summary']['auc']['mean']:.4f} {time.time()-t0:.0f}s", flush=True)
(RES / "gam_stage1.json").write_text(json.dumps(s1, indent=1))
s2 = {}
for kind, cls, fn in [("ramp", MonoRampGAM, ramp_gam_from_json), ("spline", MonoSplineGAM, bspline_gam_from_json)]:
    for r in sorted([r for r in s1.values() if r["kind"] == kind], key=lambda r: r["summary"]["logloss"]["mean"])[:2]:
        k = f"{kind}gam lam={r['lam']}"; t0 = time.time()
        s2[k] = dict(r, **family_stage2(k.replace(" ", "_").replace("=", ""), lambda: cls(r["lam"]), lambda m: m.export(), fn))
        print("stage2", k, f"{s2[k]['summary']['logloss']['mean']:.5f}±{s2[k]['summary']['logloss']['sd']:.5f} size {s2[k]['size']['bytes']} parity {s2[k]['export_parity_max_abs']:.2e} {time.time()-t0:.0f}s", flush=True)
        (RES / "gam_stage2.json").write_text(json.dumps(s2, indent=1))
