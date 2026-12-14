"""Comparison plots. Fixed colour per candidate (validated categorical order, light surface); small multiples so
every panel holds at most two series; production RF drawn in grey as the shared reference; direct labels."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lib import *

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.8, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
COL = {"lr_prod": "#f47230", "rf_prod": "#257de0", "rf_report": "#f2a600", "rf_opt": "#00b894", "hgb_mono2": "#ee7fac",
       "hgb_mono6": "#008a17", "gam_ramp": "#6a4ce2", "gam_spline": "#ec4647"}
REF = "#9c9c9c"; INK = "#191919"; SOFT = "#666666"; GAPC = "#f6e3c7"
CV = json.loads((RES / "comparison_cv.json").read_text()); IDS = list(CV)
HO = json.loads((RES / "holdout.json").read_text())["results"] if (RES / "holdout.json").exists() else None
FINE = json.loads((RES / "fine_grids.json").read_text())
SHORT = {"lr_prod": "LR (production)", "rf_prod": "RF (production)", "rf_report": "RF (report config)", "rf_opt": "RF (optimised)",
         "hgb_mono2": "Monotone HGB, 2 features", "hgb_mono6": "Monotone HGB, 6 features", "gam_ramp": "Monotone piecewise-linear GAM", "gam_spline": "Monotone cubic-spline GAM"}
stepwise = lambda cid: CV[cid]["family"] in ("RF", "HGB")

def gaps(ax, f, lo=None, hi=None):
    for a, b in gap_intervals(f):
        if (a, b) in ((200, 220), (6.6, 6.8), (100, 126), (5.0, 5.7)): ax.axvspan(a, b, color=GAPC, lw=0, zorder=0)
    for v in observed_values(f): ax.axvline(v, color="#d0d0d0", lw=0.6, zorder=0)

def scenario_grid(f, prof, fname, title, xlab, grid):
    n = len(IDS); cols = 4; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.6 * rows), sharey=True)
    for ax, cid in zip(axes.flat, IDS):
        gaps(ax, f); ref = CV["rf_prod"]["curves"][prof][f]; cur = CV[cid]["curves"][prof][f]
        if cid != "rf_prod": ax.plot(grid, ref, color=REF, lw=1.4, drawstyle="steps-post", label="RF (production)")
        ax.plot(grid, cur, color=COL[cid], lw=2.2, drawstyle="steps-post" if stepwise(cid) else "default")
        ax.set_title(SHORT[cid], fontsize=10, color=INK, loc="left"); ax.set_ylim(-2, 102); ax.set_xlabel(xlab, color=SOFT)
        sc = CV[cid]["scenarios"]["A" if f == GLU else "B"]
        ax.text(0.02, 0.97, f"{'210→211' if f == GLU else '6.7→6.8'}: {sc['before']:.2f}% → {sc['after']:.2f}%", transform=ax.transAxes, va="top", fontsize=9, color=INK)
    for ax in axes.flat[n:]: ax.set_visible(False)
    for ax in axes[:, 0]: ax.set_ylabel("estimate (%)", color=SOFT)
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Shaded: gaps with no records where the observed rate changes (the curve there is the model's assumption). Thin lines: values present in the data. Grey: production Random Forest.", fontsize=9, color=SOFT)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97)); fig.savefig(PLOTS / fname, dpi=130); plt.close(fig)

scenario_grid(GLU, "Scenario A", "c1_scenarioA_glucose.png", "Scenario A (female, 42, BMI 27.3, HbA1c 5.5, smoking No Info): blood glucose varied", "Blood glucose (mg/dL)", GRIDS[GLU])
scenario_grid(HBA, "Scenario B", "c2_scenarioB_hba1c.png", "Scenario B (female, 51, BMI 31.9, glucose 210, smoking No Info): HbA1c varied", "HbA1c (%)", GRIDS[HBA])

# Fine-resolution view of the two critical gaps: small multiples, two related candidates per panel, legend in each panel
PAIRS = [("lr_prod", "rf_prod"), ("rf_report", "rf_opt"), ("hgb_mono2", "hgb_mono6"), ("gam_ramp", "gam_spline")]
fig, axes = plt.subplots(2, 4, figsize=(16, 7.4), sharey=True)
for r, (k, f, lab) in enumerate([("A", GLU, "Blood glucose (mg/dL), step 0.25"), ("B", HBA, "HbA1c (%), step 0.01")]):
    g = np.array(FINE[f]); lo, hi = (200, 220) if f == GLU else (6.6, 6.8)
    for c, pair in enumerate(PAIRS):
        ax = axes[r, c]; ax.axvspan(lo, hi, color=GAPC, lw=0, zorder=0)
        for j, cid in enumerate(pair):
            ax.plot(g, CV[cid]["fine"][k], color=COL[cid], lw=2.2, ls="--" if j == 1 else "-",
                    drawstyle="steps-post" if stepwise(cid) else "default", label=SHORT[cid])
        ax.legend(loc="center right" if r == 0 else "lower right", fontsize=8, frameon=True, framealpha=0.95, edgecolor="#d0d0d0")
        ax.set_xlabel(lab, color=SOFT); ax.set_ylim(-2, 102)
        if c == 0: ax.set_ylabel(f"Scenario {k}: estimate (%)", color=SOFT)
        ax.set_title(f"Scenario {k}, gap {lo}–{hi}", loc="left", fontsize=10)
fig.text(0.01, 0.005, "Shaded: no training records between the two observed values; the curve there is the model's assumption, not learned from data.", fontsize=9, color=SOFT)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(PLOTS / "c3_gap_zoom.png", dpi=130); plt.close(fig)

# Calibration: out-of-fold predictions of repeat 1 (every training record predicted once), 10 quantile bins
d = get_data(); y = d["ytr"]
fig, axes = plt.subplots(2, 4, figsize=(15, 7.4), sharex=True, sharey=True)
for ax, cid in zip(axes.flat, IDS):
    p = np.load(CACHE / f"oof_final_{cid}.npy"); edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    mp = [p[idx == b].mean() for b in range(len(edges) - 1)]; mo = [y[idx == b].mean() for b in range(len(edges) - 1)]
    ax.plot([0, 1], [0, 1], color="#c8c8c8", lw=1, ls=":"); ax.plot(mp, mo, color=COL[cid], lw=2, marker="o", ms=5)
    e = CV[cid]["cv"]["ece10q"]; ax.set_title(SHORT[cid], fontsize=10, loc="left")
    ax.text(0.04, 0.93, f"ECE {e['mean']:.4f} ± {e['sd']:.4f}", transform=ax.transAxes, fontsize=9, color=INK)
for ax in axes[1]: ax.set_xlabel("mean estimate in bin", color=SOFT)
for ax in axes[:, 0]: ax.set_ylabel("observed rate in bin", color=SOFT)
fig.suptitle("Calibration on out-of-fold training predictions (repeat 1 of the fixed folds), 10 equal-count bins", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(PLOTS / "c4_calibration.png", dpi=130); plt.close(fig)

# Metric dot plot: CV mean ± SD (and held-out point if available)
mets = [("logloss", "Log loss (lower is better)"), ("brier", "Brier score (lower)"), ("ece10q", "Calibration error, ECE (lower)"),
        ("auc", "ROC-AUC (higher)"), ("pr_auc", "PR-AUC (higher)"), ("mid_auc", "ROC-AUC, uncertain middle region (higher)")]
fig, axes = plt.subplots(2, 3, figsize=(15, 6.8), sharey=True)
ys = np.arange(len(IDS))[::-1]
for ax, (m, lab) in zip(axes.flat, mets):
    for yy, cid in zip(ys, IDS):
        s = CV[cid]["cv"][m]; ax.errorbar(s["mean"], yy, xerr=s["sd"], fmt="o", color=COL[cid], ms=7, capsize=3, lw=1.5)
        if HO and m in HO[cid]["point"]: ax.plot(HO[cid]["point"][m], yy - 0.25, marker="D", ms=5, mfc="white", mec=COL[cid], ls="none")
    ax.set_title(lab, fontsize=10, loc="left"); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
axes[0, 0].set_yticks(ys, [SHORT[c] for c in IDS]); axes[1, 0].set_yticks(ys, [SHORT[c] for c in IDS])
fig.text(0.01, 0.005, "Dots: mean over the 15 fixed folds, bars ± 1 SD." + (" Open diamonds: single held-out test evaluation after freezing." if HO else ""), fontsize=9, color=SOFT)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(PLOTS / "c5_metrics.png", dpi=130); plt.close(fig)

# Sensitivity: largest adjacent-step change per feature (profiles + 400 training anchors)
feats = [(GLU, "Glucose (step 1)"), (HBA, "HbA1c (step 0.1)"), ("age", "Age (step 1)"), ("bmi", "BMI (step 0.1)")]
fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
for ax, (f, lab) in zip(axes, feats):
    for yy, cid in zip(ys, IDS):
        s = CV[cid]["sensitivity"][f]; ax.barh(yy, s["max_pp"], color=COL[cid], height=0.62)
        ax.text(s["max_pp"] + 1, yy, f"{s['max_pp']:.1f}", va="center", fontsize=8, color=INK)
    ax.set_title(lab, fontsize=10, loc="left"); ax.set_xlim(0, 112); ax.set_xlabel("max change between neighbouring inputs (points)", color=SOFT, fontsize=8); ax.grid(axis="y", visible=False)
axes[0].set_yticks(ys, [SHORT[c] for c in IDS])
fig.tight_layout(); fig.savefig(PLOTS / "c6_max_step.png", dpi=130); plt.close(fig)

# 2-D view: estimate over glucose x HbA1c for the Scenario A profile (one hue, light to dark)
gg = np.arange(80, 300.001, 2.0); hh = np.round(np.arange(3.5, 9.0001, 0.05), 2)
import pickle
fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharex=True, sharey=True)
base = vec(SCEN["A"][0])
for ax, cid in zip(axes.flat, IDS):
    m = pickle.loads((CACHE / f"final_{cid}.pkl").read_bytes())
    G, H = np.meshgrid(gg, hh); Z = np.tile(base, (G.size, 1)); Z[:, FEATURES.index(GLU)] = G.ravel(); Z[:, FEATURES.index(HBA)] = H.ravel()
    P = m.predict_proba(pd.DataFrame(Z, columns=FEATURES))[:, 1].reshape(G.shape) * 100
    im = ax.pcolormesh(gg, hh, P, cmap="Blues", vmin=0, vmax=100, shading="nearest")
    for v in observed_values(GLU): ax.axvline(v, color="#ffffff", lw=0.3, alpha=0.6)
    for v in observed_values(HBA): ax.axhline(v, color="#ffffff", lw=0.3, alpha=0.6)
    ax.set_title(SHORT[cid], fontsize=10, loc="left"); ax.grid(False)
for ax in axes[1]: ax.set_xlabel("Blood glucose (mg/dL)", color=SOFT)
for ax in axes[:, 0]: ax.set_ylabel("HbA1c (%)", color=SOFT)
fig.colorbar(im, ax=axes, shrink=0.6, label="estimate (%)")
fig.suptitle("Estimate over glucose × HbA1c, other inputs as Scenario A. White lines: values present in the data.", x=0.01, ha="left", fontsize=12)
fig.savefig(PLOTS / "c7_glucose_hba1c_maps.png", dpi=110, bbox_inches="tight"); plt.close(fig)
print("plots written")
