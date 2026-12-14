"""POST-HOC, not used for selection (the frozen list is fixed). How the smoothing strength trades log loss against
the size of the steepest step, for the two monotone GAMs, including values beyond the pre-registered grid edge."""
import json
from lib import *
from models_exp import MonoRampGAM, MonoSplineGAM
d = get_data(); out = {}
for kind, cls, lams in [("ramp", MonoRampGAM, [1e-6, 3e-6, 1e-5, 1e-4, 1e-3]), ("spline", MonoSplineGAM, [0.03, 0.1, 0.3, 3.0, 30.0])]:
    for lam in lams:
        s = summarize(cv_eval(lambda: cls(lam), fold_ids=range(5))); full = cls(lam).fit(d["Xtr"], d["ytr"]); pr = lambda X: full.predict_proba(X)[:, 1]
        sens = sensitivity(pr, [vec(p) for p in profiles().values()], feats=(GLU, HBA))
        out[f"{kind} lam={lam}"] = dict(kind=kind, lam=lam, logloss=s["logloss"], auc=s["auc"], ece10q=s["ece10q"], scenarios=scenarios(pr),
                                       max_step_glucose=sens[GLU]["max_pp"], max_step_hba1c=sens[HBA]["max_pp"])
        r = out[f"{kind} lam={lam}"]; print(f"{kind} lam={lam}: logloss {s['logloss']['mean']:.5f} maxstep glu {r['max_step_glucose']:.1f} hba {r['max_step_hba1c']:.1f} A {r['scenarios']['A']['before']:.2f}->{r['scenarios']['A']['after']:.2f} B {r['scenarios']['B']['before']:.2f}->{r['scenarios']['B']['after']:.2f}", flush=True)
(RES / "posthoc_smoothing.json").write_text(json.dumps(out, indent=1))
