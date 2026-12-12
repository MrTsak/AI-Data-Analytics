"""Builds the optimisation report page from the JSON results (no dataset records are read or written)."""
import json, html
from pathlib import Path
EXP = Path(__file__).resolve().parent.parent; RES = EXP / "results"
OUT = EXP / "report" / "optimisation_report.html"  # archived copy: was a temporary working path
CV = json.loads((RES / "comparison_cv.json").read_text())
HO = json.loads((RES / "holdout.json").read_text())
BR = json.loads((RES / "browser_chromium.json").read_text())
PH = json.loads((RES / "posthoc_smoothing.json").read_text())
UC = json.loads((RES / "rule_positive_underconfidence.json").read_text())
COV = json.loads((RES / "coverage.json").read_text())
IDS = list(CV)
NAME = {"lr_prod": "LR (production)", "rf_prod": "RF (production)", "rf_report": "RF (report config)", "rf_opt": "RF (optimised)",
        "hgb_mono2": "Monotone HGB, 2 features", "hgb_mono6": "Monotone HGB, 6 features", "gam_ramp": "Monotone piecewise-linear GAM",
        "gam_spline": "Monotone cubic-spline GAM"}
COL = {"lr_prod": "#f47230", "rf_prod": "#257de0", "rf_report": "#f2a600", "rf_opt": "#00b894", "hgb_mono2": "#ee7fac",
       "hgb_mono6": "#008a17", "gam_ramp": "#6a4ce2", "gam_spline": "#ec4647"}
CFG = {"lr_prod": "StandardScaler + LogisticRegression, C 0.1",
       "rf_prod": "150 trees, max_features sqrt (3 of 12), max_depth 7, min_samples_split 8",
       "rf_report": "150 trees, max_features 0.5, min_samples_leaf 20, max_depth 7",
       "rf_opt": "150 trees, max_features 1.0, min_samples_leaf 40, max_depth 10",
       "hgb_mono2": "HistGradientBoosting, learning rate 0.1, 15 leaves, min leaf 100, L2 1.0; increasing in glucose and HbA1c",
       "hgb_mono6": "As above with learning rate 0.05; also increasing in age, BMI, hypertension, heart disease",
       "gam_ramp": "Additive logit; piecewise-linear ramps with knots at the recorded lab values; coefficients ≥ 0; ridge λ 1e-5",
       "gam_spline": "pyGAM LogisticGAM; 20 cubic B-splines with monotone_inc on glucose and HbA1c, 12 on age and BMI; λ 0.3"}
SHORTN = {"lr_prod": "LR (production)", "rf_prod": "RF (production)", "rf_report": "RF (report config)", "rf_opt": "RF (optimised)",
          "hgb_mono2": "Monotone HGB-2", "hgb_mono6": "Monotone HGB-6", "gam_ramp": "Piecewise-linear GAM", "gam_spline": "Cubic-spline GAM"}
e = html.escape
f4 = lambda x: f"{x:.4f}"
pct = lambda x: f"{x:.2f}"

def kb(b): return f"{b/1024:.1f} KB" if b < 1024 * 1024 else f"{b/1024/1024:.2f} MB"

def sw(cid): return f'<span class="sw" style="background:{COL[cid]}"></span>'

# Hero: before/after dumbbells for both scenarios
def dumb(k):
    rows = []
    for cid in IDS:
        s = CV[cid]["scenarios"][k]; a, b = s["before"], s["after"]; lo, hi = min(a, b), max(a, b)
        rows.append(f'<div class="db"><div class="dn">{sw(cid)}{e(SHORTN[cid])}</div><div class="dt"><span class="dl" style="left:{lo}%;width:{hi-lo}%"></span>'
                    f'<span class="dd o" style="left:{a}%"></span><span class="dd" style="left:{b}%;background:{COL[cid]}"></span></div>'
                    f'<div class="dv">{a:.1f} → {b:.1f}</div></div>')
    return "".join(rows)

def cv_table():
    m = ["logloss", "brier", "ece10q", "auc", "pr_auc", "recall", "precision", "f1", "accuracy"]
    head = "".join(f"<th>{h}</th>" for h in ["Log loss ± SD", "Brier", "ECE", "ROC-AUC", "PR-AUC", "Recall", "Precision", "F1", "Accuracy"])
    best = {k: (min if k in ("logloss", "brier", "ece10q") else max)(CV[c]["cv"][k]["mean"] for c in IDS) for k in m}
    body = ""
    for c in IDS:
        cells = ""
        for k in m:
            v = CV[c]["cv"][k]; txt = f4(v["mean"]) + (f" ± {v['sd']:.4f}" if k == "logloss" else "")
            cells += f'<td{" class=good" if abs(v["mean"]-best[k]) < 1e-12 else ""}>{txt}</td>'
        body += f"<tr><td>{sw(c)}{e(NAME[c])}</td>{cells}</tr>"
    return f'<div class="scroll"><table><thead><tr><th>Candidate</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def ho_table():
    m = [("logloss", "Log loss"), ("brier", "Brier"), ("ece10q", "ECE"), ("auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("recall", "Recall"), ("precision", "Precision")]
    head = "".join(f"<th>{h}<br><span class=note>95% CI</span></th>" for _, h in m)
    body = ""
    for c in IDS:
        r = HO["results"][c]; cells = ""
        for k, _ in m:
            ci = r["ci95"].get(k); cells += f'<td>{f4(r["point"][k])}' + (f'<br><span class=note>{ci[0]:.4f}–{ci[1]:.4f}</span>' if ci else "") + "</td>"
        body += f"<tr><td>{sw(c)}{e(NAME[c])}</td>{cells}</tr>"
    return f'<div class="scroll"><table><thead><tr><th>Candidate</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def scen_table():
    body = ""
    for c in IDS:
        A = CV[c]["scenarios"]["A"]; B = CV[c]["scenarios"]["B"]; fa = CV[c]["fine"]
        body += (f"<tr><td>{sw(c)}{e(NAME[c])}</td><td>{pct(A['before'])}</td><td>{pct(A['after'])}</td><td><b>{A['change']:+.2f}</b></td>"
                 f"<td>{pct(B['before'])}</td><td>{pct(B['after'])}</td><td><b>{B['change']:+.2f}</b></td></tr>")
    return ('<div class="scroll"><table><thead><tr><th>Candidate</th><th>A at 210</th><th>A at 211</th><th>Change (points)</th>'
            f'<th>B at 6.7</th><th>B at 6.8</th><th>Change (points)</th></tr></thead><tbody>{body}</tbody></table></div>')

def sens_table():
    F = [("blood_glucose_level", "Glucose"), ("HbA1c_level", "HbA1c"), ("age", "Age"), ("bmi", "BMI")]
    head = "".join(f"<th>{h} max</th>" for _, h in F) + "<th>Glucose steps &gt; 20</th><th>HbA1c steps &gt; 20</th><th>Downward steps &gt; 0.5 (all four)</th><th>Peaks inside gaps</th>"
    body = ""
    for c in IDS:
        s = CV[c]["sensitivity"]
        cells = "".join(f'<td{" class=bad" if s[f]["max_pp"] > 50 else ""}>{s[f]["max_pp"]:.1f}</td>' for f, _ in F)
        down = sum(s[f]["downward_gt_0_5pp"] for f, _ in F); peaks = sum(s[f]["peaks_inside_gaps"] for f, _ in F)
        cells += f'<td>{s["blood_glucose_level"]["n_gt_20"]}</td><td>{s["HbA1c_level"]["n_gt_20"]}</td><td{" class=bad" if down > 0 else ""}>{down}</td><td>{peaks}</td>'
        body += f"<tr><td>{sw(c)}{e(NAME[c])}</td>{cells}</tr>"
    return f'<div class="scroll"><table><thead><tr><th>Candidate</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def posthoc_table():
    body = ""
    for k, v in PH.items():
        body += (f"<tr><td>{e(k.replace('lam=', 'λ '))}</td><td>{v['logloss']['mean']:.5f}</td><td>{v['max_step_glucose']:.1f}</td><td>{v['max_step_hba1c']:.1f}</td>"
                 f"<td>{v['scenarios']['A']['before']:.1f} → {v['scenarios']['A']['after']:.1f}</td><td>{v['scenarios']['B']['before']:.1f} → {v['scenarios']['B']['after']:.1f}</td></tr>")
    return ('<div class="scroll"><table><thead><tr><th>Model, smoothing</th><th>Log loss (5 folds)</th><th>Glucose max step</th><th>HbA1c max step</th><th>Scenario A</th><th>Scenario B</th></tr></thead>'
            f"<tbody>{body}</tbody></table></div>")

def uc_table():
    body = ""
    for c in IDS:
        u = UC[c]; r = HO["results"][c]["point"]
        body += (f"<tr><td>{sw(c)}{e(NAME[c])}</td><td>{r['rule_mean']*100:.1f}</td><td>{r['rule_min']*100:.1f}</td><td>{u['lt50']}</td><td>{u['lt90']}</td><td>{u['lt99']}</td>"
                 f"<td>{r['low_max']*100:.1f}</td></tr>")
    return ('<div class="scroll"><table><thead><tr><th>Candidate</th><th>Mean estimate, rule-positive (%)</th><th>Lowest (%)</th><th>Below 50%</th><th>Below 90%</th><th>Below 99%</th>'
            f'<th>Highest estimate, low-risk region (%)</th></tr></thead><tbody>{body}</tbody></table></div>')

def browser_table():
    body = ""
    for c in IDS:
        b = BR["models"][c]; sz = CV[c]["size"]
        par = b["parity_max_abs"]; ptxt = "0" if par == 0 else f"{par:.1e}"
        body += (f"<tr><td>{sw(c)}{e(NAME[c])}</td><td>{kb(sz['bytes'])}</td><td>{kb(sz['gzip_bytes'])}</td><td>{kb(b['heap_bytes'])}</td>"
                 f"<td>{b['fetch_parse_ms']:.1f}</td><td>{b['us_per_prediction']:.2f}</td><td>{ptxt}</td></tr>")
    return ('<div class="scroll"><table><thead><tr><th>Candidate</th><th>JSON</th><th>Gzipped</th><th>Heap</th><th>Fetch + parse (ms)</th><th>µs per estimate</th><th>Max |JS − Python|</th></tr></thead>'
            f"<tbody>{body}</tbody></table></div>")

def cfg_table():
    body = "".join(f"<tr><td>{sw(c)}{e(NAME[c])}</td><td style='text-align:left'>{e(CFG[c])}</td></tr>" for c in IDS)
    return f'<div class="scroll"><table><thead><tr><th>Candidate</th><th style="text-align:left">Configuration (fitted on all 76,902 training rows)</th></tr></thead><tbody>{body}</tbody></table></div>'

S = lambda c, f: CV[c]["sensitivity"][f]["max_pp"]
page = (EXP / "scripts" / "20_report_template.html").read_text()
subs = {
    "DUMB_A": dumb("A"), "DUMB_B": dumb("B"), "CFG": cfg_table(), "CVT": cv_table(), "HOT": ho_table(), "SCT": scen_table(), "SENS": sens_table(),
    "PH": posthoc_table(), "UC": uc_table(), "BRT": browser_table(),
    "RAMP_GLU": f"{S('gam_ramp','blood_glucose_level'):.1f}", "PROD_GLU": f"{S('rf_prod','blood_glucose_level'):.1f}",
    "RAMP_HBA": f"{S('gam_ramp','HbA1c_level'):.1f}", "PROD_HBA": f"{S('rf_prod','HbA1c_level'):.1f}",
    "HEAP": kb(BR["total_heap_all_models"]), "CHROME": BR["chromium"], "CSP": e(BR["csp"]),
    "COV_SHARE": f"{COV['share_training_records_in_poorly_represented_cells']*100:.1f}", "COV_NE": str(COV["cells_nonempty"]), "COV_K": str(COV["cells_ge_k"]),
    "COV_TOT": str(COV["cells_total_possible"]),
}
for k, v in subs.items(): page = page.replace("{{" + k + "}}", v)
assert "{{" not in page, page[page.index("{{"):page.index("{{") + 40]
OUT.write_text(page); print("written", OUT, len(page))
