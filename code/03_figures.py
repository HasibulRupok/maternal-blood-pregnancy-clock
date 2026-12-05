"""Step 3: figures for the paper (reads results/tables written by 02_analysis.py)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
PROC = os.path.join(ROOT, "data", "processed")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
TERM, CASE = "#4C72B0", "#C44E52"
MAIN = "Elastic net (anchor-mapped)"

pred = pd.read_csv(os.path.join(TAB, "predictions.csv"))
pred = pred[pred["model"] == MAIN]
clock = pd.read_csv(os.path.join(TAB, "clock_performance.csv"))
meta = {c: pd.read_csv(os.path.join(PROC, f"{c}_meta.csv"), index_col=0) for c in ["detroit", "calgary", "newyork", "vdaart"]}

# ---------------- Figure 1: predicted vs actual GA
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1), sharey=True)
labels = {"detroit": ("Detroit (out-of-fold)", "Detroit (internal, nested CV)"),
          "calgary": ("Calgary, all women", "Calgary (external)"),
          "newyork": ("New York, healthy", "New York (external)"),
          "vdaart": ("VDAART, 10-19 wk", "VDAART (external)")}
for ax, c in zip(axes, labels):
    m = meta[c]
    p = pred[pred["cohort"] == c].set_index("sample")["pred"]
    m = m.loc[m.index.intersection(p.index)]
    if c == "detroit":
        m = m[(m["outcome"] != "PE") & (m["days_to_delivery"] > 0)]
    m = m.assign(pred=p.reindex(m.index))
    case = m["outcome"].isin(["sPTB", "PTB"])
    ax.scatter(m.loc[~case, "ga"], m.loc[~case, "pred"], s=6, alpha=0.55, color=TERM, lw=0, label="term")
    if case.any():
        ax.scatter(m.loc[case, "ga"], m.loc[case, "pred"], s=6, alpha=0.55, color=CASE, lw=0, label="sPTB")
    ax.plot([5, 42], [5, 42], color="grey", lw=0.8, ls="--")
    r = clock[(clock["model"] == MAIN) & (clock["cohort"] == labels[c][1])].iloc[0]
    ax.set_title(labels[c][0], fontsize=8)
    ax.text(0.04, 0.96, f"MAE {r.MAE:.1f} wk\nr = {r.r:.2f}", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlim(5, 42); ax.set_ylim(5, 42)
axes[0].set_ylabel("Clock-predicted GA (wk)")
axes[1].legend(loc="lower right", frameon=False, fontsize=7, markerscale=2)
fig.supxlabel("Gestational age at sampling (weeks)", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_clock.pdf")); fig.savefig(os.path.join(FIG, "fig1_clock.png"))

# ---------------- Figure 2: acceleration by outcome + forest plot
A = pd.read_csv(os.path.join(TAB, "acceleration_samples_main.csv"), index_col=0)
acc = pd.read_csv(os.path.join(TAB, "acceleration.csv"))
fig = plt.figure(figsize=(7.2, 2.6))
ax = fig.add_axes([0.07, 0.2, 0.43, 0.72])
pos, ticks, tl = 0, [], []
for c, cl in [("detroit", "Detroit"), ("calgary", "Calgary")]:
    for w in ["T1", "T2"]:
        for k, (st, col) in enumerate([("term", TERM), ("sPTL", CASE), ("PPROM", "#DD8452")]):
            v = A[(A["cohort"] == c) & (A["window"] == w) & (A["subtype"] == st)]["accel"]
            x = pos + k * 0.8
            ax.boxplot(v, positions=[x], widths=0.6, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=col, alpha=0.35, lw=0.6), medianprops=dict(color="k", lw=0.8),
                       whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
            ax.scatter(x + np.random.default_rng(1).uniform(-0.18, 0.18, len(v)), v, s=3, color=col, lw=0, alpha=0.8)
        ticks.append(pos + 0.8); tl.append(f"{cl}\n{w}")
        pos += 3
ax.axhline(0, color="grey", lw=0.6, ls="--")
ax.set_xticks(ticks); ax.set_xticklabels(tl)
ax.set_ylabel("GA acceleration (wk)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=TERM, alpha=0.5, label="term"), Patch(color=CASE, alpha=0.5, label="sPTL"),
                   Patch(color="#DD8452", alpha=0.5, label="PPROM")], frameon=False, fontsize=7, ncol=3, loc="upper left")
ax.set_title("A", loc="left", fontweight="bold")

ax2 = fig.add_axes([0.66, 0.2, 0.32, 0.72])
f = acc[(acc["model"] == MAIN) & (acc["comparison"] == "sPTB vs term")].copy()
order = [("detroit", "T1"), ("calgary", "T1"), ("pooled (fixed effect)", "T1"),
         ("detroit", "T2"), ("calgary", "T2"), ("pooled (fixed effect)", "T2")]
names = {"detroit": "Detroit", "calgary": "Calgary", "pooled (fixed effect)": "Pooled"}
for i, (c, w) in enumerate(order):
    r = f[(f["cohort"] == c) & (f["window"] == w)].iloc[0]
    y = len(order) - i
    mk = "D" if c.startswith("pooled") else "s"
    ax2.errorbar(r.OR, y, xerr=[[r.OR - r.OR_lo], [r.OR_hi - r.OR]], fmt=mk, color="k", ms=3.5, lw=0.8, capsize=2)
    ax2.text(1.0, y, "", fontsize=7)
ax2.set_yticks(range(len(order), 0, -1)); ax2.set_yticklabels([f"{names[c]} {w}" for c, w in order])
ax2.axvline(1, color="grey", lw=0.6, ls="--")
ax2.set_xlim(0.9, 1.35)
ax2.set_xlabel("OR for sPTB per week of acceleration")
ax2.set_title("B", loc="left", fontweight="bold")
fig.savefig(os.path.join(FIG, "fig2_acceleration.pdf")); fig.savefig(os.path.join(FIG, "fig2_acceleration.png"))

# ---------------- Figure 3: cell-score trajectories in Detroit term women + model comparison
cs = pd.read_csv(os.path.join(TAB, "cellscores_detroit.csv"), index_col=0)
m = meta["detroit"]; m = m[(m["outcome"] == "term") & (m["days_to_delivery"] > 0)]
cs = cs.loc[cs.index.intersection(m.index)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
import statsmodels.api as sm
cols = plt.cm.tab10(np.arange(cs.shape[1]))
for k, col in zip(cs.columns, cols):
    lw = sm.nonparametric.lowess(cs[k], m.loc[cs.index, "ga"], frac=0.5)
    a1.plot(lw[:, 0], lw[:, 1], color=col, lw=1.2, label=k)
a1.axhline(0, color="grey", lw=0.5, ls=":")
a1.set_xlabel("Gestational age at sampling (wk)"); a1.set_ylabel("Marker score (SD units)")
a1.legend(frameon=False, fontsize=6, ncol=2)
a1.set_title("A", loc="left", fontweight="bold")
models = ["Elastic net (anchor-mapped)", "Elastic net (cell-adjusted)", "Ridge, cell scores only", "Elastic net (naive z-score)"]
short = ["Full\nclock", "Cell-\nadjusted", "Cell scores\nonly", "Naive\nz-score"]
coh = ["Detroit (internal, nested CV)", "Calgary (external)", "New York (external)", "VDAART (external)"]
cl = ["Detroit", "Calgary", "New York", "VDAART"]
wdt = 0.2
for j, (cc, lab) in enumerate(zip(coh, cl)):
    vals = [clock[(clock["model"] == mm) & (clock["cohort"] == cc)]["MAE"].iloc[0] for mm in models]
    a2.bar(np.arange(len(models)) + (j - 1.5) * wdt, vals, wdt, label=lab, color=plt.cm.Greys(0.3 + 0.18 * j))
a2.set_xticks(np.arange(len(models))); a2.set_xticklabels(short, fontsize=6.5)
a2.set_ylabel("MAE (weeks)"); a2.legend(frameon=False, fontsize=6.5)
a2.set_title("B", loc="left", fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_cells.pdf")); fig.savefig(os.path.join(FIG, "fig3_cells.png"))
print("figures written")
