"""Step 2: maternal whole-blood transcriptomic pregnancy clock.

Pre-specified primary analyses (fixed in this script before any outcome model was run):
  P1. External accuracy (MAE, weeks) of an elastic-net GA clock trained on Detroit term women
      and applied once to Calgary after the outcome-blind anchor mapping.
  P2. Association of transcriptomic GA acceleration at 17-23 weeks (T1) with spontaneous
      preterm birth, pooled over Detroit (internal, out-of-fold) and Calgary (external).
Everything else is secondary.
"""
import os, json, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RAW = os.path.join(ROOT, "data", "raw")
RES = os.path.join(ROOT, "results")
os.makedirs(os.path.join(RES, "tables"), exist_ok=True)
SEED = 20261204
rng = np.random.default_rng(SEED)
N_REPEATS = int(os.environ.get("N_REPEATS", 5))
N_BOOT = 2000
W1, W2 = (17, 23, 20), (27, 33, 30)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ load
def load(c):
    return pd.read_pickle(os.path.join(PROC, f"{c}_expr.pkl")), pd.read_csv(os.path.join(PROC, f"{c}_meta.csv"), index_col=0)

E, M = {}, {}
for c in ["detroit", "calgary", "newyork", "vdaart"]:
    E[c], M[c] = load(c)
    E[c].index = E[c].index.astype(str)

# Detroit: drop preeclampsia and any sample drawn on the day of delivery
md = M["detroit"]
md = md[(md["outcome"] != "PE") & (md["days_to_delivery"] > 0)].copy()
M["detroit"] = md
E["detroit"] = E["detroit"][md.index]

# New York: remove batch means (batches are balanced over time points; label-free)
en, mn = E["newyork"], M["newyork"]
for b in mn["batch"].unique():
    cols = mn.index[mn["batch"] == b]
    en.loc[:, cols] = en[cols].sub(en[cols].mean(axis=1), axis=0).add(en.mean(axis=1), axis=0)
E["newyork"] = en

# ------------------------------------------------------------------ gene universe
common = set(E["detroit"].index)
for c in ["calgary", "newyork", "vdaart"]:
    common &= set(E[c].index)
common = sorted(common)
expressed = pd.Series(True, index=common)
for c in E:
    mu = E[c].loc[common].mean(axis=1)
    expressed &= mu > mu.quantile(0.30)
genes = expressed[expressed].index.tolist()
log("common genes", len(common), "expressed in all cohorts", len(genes))
for c in E:
    E[c] = E[c].loc[genes]

# symbols
import gzip, io
with gzip.open(os.path.join(RAW, "GPL10558.annot.gz"), "rt", encoding="utf-8", errors="replace") as fh:
    ann = pd.read_csv(io.StringIO("".join(l for l in fh if not l.startswith(("!", "#", "^")))), sep="\t", dtype=str)
sym = ann.dropna(subset=["Gene ID", "Gene symbol"]).drop_duplicates("Gene ID").set_index("Gene ID")["Gene symbol"]
SYM = {g: sym.get(g, g) for g in genes}
ENT = {v: k for k, v in SYM.items()}


# ------------------------------------------------------------------ windows / anchors
def one_per_window(meta, windows=(W1, W2)):
    out = []
    for lo, hi, mid in windows:
        s = meta[(meta["ga"] >= lo) & (meta["ga"] <= hi)].copy()
        s["d"] = (s["ga"] - mid).abs()
        s = s.sort_values("d").groupby("woman").head(1)
        s["window"] = "T1" if mid == 20 else "T2"
        out.append(s.drop(columns="d"))
    return pd.concat(out)


def stats_of(e, idx):
    x = e[idx]
    return x.mean(axis=1), x.std(axis=1).replace(0, np.nan).fillna(1.0)

# Detroit training reference: all (non-PE) women, one sample per window, outcome-blind
anchD = one_per_window(M["detroit"])
muD, sdD = stats_of(E["detroit"], anchD.index)


def zmap(c, scheme="anchor"):
    """Return genes x samples standardised onto the Detroit training scale."""
    e, m = E[c], M[c]
    if scheme == "naive":  # each cohort standardised on all of its own samples
        return e.sub(e.mean(axis=1), axis=0).div(e.std(axis=1), axis=0)
    if c == "detroit":
        return e.sub(muD, axis=0).div(sdD, axis=0)
    if c == "vdaart":  # early-pregnancy anchor window, matched in Detroit
        lo, hi = m["ga"].min(), m["ga"].max()
        mid = m["ga"].median()
        a_c = m.index
        a_d = one_per_window(M["detroit"], windows=((lo, hi, mid),)).index
    else:
        a_c = one_per_window(m).index if c == "newyork" else m.index
        a_d = anchD.index
    mu_c, sd_c = stats_of(e, a_c)
    mu_d, sd_d = stats_of(E["detroit"], a_d)
    z = e.sub(mu_c, axis=0).div(sd_c, axis=0)
    return z.mul(sd_d / sdD, axis=0).add((mu_d - muD) / sdD, axis=0)

Z = {c: zmap(c) for c in E}
Zn = {c: zmap(c, "naive") for c in E}
for c in ["newyork", "calgary"]:
    log(c, "anchor samples", len(one_per_window(M[c])) if c == "newyork" else len(M[c]))

# ------------------------------------------------------------------ cell-type marker scores
MARKERS = {
    "Neutrophils": ["FCGR3B", "CXCR2", "CSF3R", "FPR1", "FPR2", "MME", "CMTM2", "PROK2", "KCNJ15", "MGAM"],
    "Monocytes": ["CD14", "FCN1", "VCAN", "CSF1R", "LYZ", "CD68", "CD300E"],
    "T cells": ["CD3D", "CD3E", "CD3G", "CD2", "CD5", "CD6", "CD28", "LCK", "TRAT1"],
    "CD8 T cells": ["CD8A", "CD8B"],
    "B cells": ["CD19", "MS4A1", "CD79A", "CD79B", "CD22", "BLK", "FCRLA", "BANK1", "PAX5"],
    "NK cells": ["KLRF1", "NCR1", "SH2D1B", "KLRD1", "GNLY"],
    "Erythroid": ["ALAS2", "CA1", "SLC4A1", "GYPA", "EPB42", "HBD", "SNCA", "TMOD1"],
    "Plasma cells": ["MZB1", "JCHAIN", "IGJ", "TNFRSF17", "TXNDC5"],
    "Platelets": ["PPBP", "PF4", "ITGA2B", "GP9", "GP1BB", "TUBB1"],
}
MARK_E = {k: [ENT[s] for s in v if s in ENT] for k, v in MARKERS.items()}
MARKER_GENES = sorted({g for v in MARK_E.values() for g in v})
log("markers available", {k: len(v) for k, v in MARK_E.items()})


def cell_scores(z):
    return pd.DataFrame({k: z.loc[v].mean(axis=0) for k, v in MARK_E.items()})

C = {c: cell_scores(Z[c]) for c in Z}


def cell_adjust_fit(z, cs):
    """Gene-on-cell-score slopes estimated in Detroit (all women, label-free)."""
    X = np.column_stack([np.ones(len(cs)), cs.values])
    B, *_ = np.linalg.lstsq(X, z.values.T, rcond=None)
    return B[1:]  # slopes only, so each cohort keeps its anchor-mapped location


B_CELL = cell_adjust_fit(Z["detroit"].drop(index=MARKER_GENES), C["detroit"])
Zc = {}
for c in Z:
    z = Z[c].drop(index=MARKER_GENES)
    Zc[c] = pd.DataFrame((z.values.T - C[c].values @ B_CELL).T, index=z.index, columns=z.columns)

# ------------------------------------------------------------------ clock training / nested CV
md = M["detroit"]
train_idx = md.index[md["outcome"] == "term"]
ptb_idx = md.index[md["outcome"] == "sPTB"]
y = md.loc[train_idx, "ga"].values
groups = md.loc[train_idx, "woman"].values
log("training samples", len(train_idx), "women", len(set(groups)), "GA", y.min(), y.max())


def make_model(kind, X, yv, g):
    cv = list(GroupKFold(n_splits=5).split(X, yv, g))
    if kind == "enet":
        mdl = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], n_alphas=30, cv=cv, max_iter=3000, tol=1e-3,
                           n_jobs=-1, random_state=SEED)
    else:
        mdl = RidgeCV(alphas=np.logspace(-3, 3, 25), cv=cv)
    return mdl.fit(X, yv)


ALL_IDX = train_idx.append(ptb_idx)
W_ALL = md.loc[ALL_IDX, "woman"].values
Y_ALL = md.loc[ALL_IDX, "ga"].values
IS_TERM = (md.loc[ALL_IDX, "outcome"] == "term").values


def nested(kind, Zd, Xcols=None):
    """Repeated grouped nested CV. All Detroit women (term and sPTB) are split into outer folds;
    each model is trained on the term women of four folds and scores every array of the fifth.
    Every array therefore gets one out-of-fold prediction per repeat, averaged over N_REPEATS."""
    X = Zd[ALL_IDX].T.values if Xcols is None else Zd.loc[ALL_IDX].values
    pred = np.zeros((N_REPEATS, len(ALL_IDX)))
    for r in range(N_REPEATS):
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=SEED + r)
        for tr, te in gkf.split(X, Y_ALL, W_ALL):
            trt = tr[IS_TERM[tr]]
            mdl = make_model(kind, X[trt], Y_ALL[trt], W_ALL[trt])
            pred[r, te] = mdl.predict(X[te])
        log(f"  {kind} repeat {r+1}/{N_REPEATS} done")
    p = pred.mean(0)
    return (pd.Series(p[IS_TERM], index=train_idx), pd.Series(p[~IS_TERM], index=ptb_idx), None)


def metrics(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    err = yp - yt
    slope = np.polyfit(yt, yp, 1)[0]
    return dict(n=len(yt), MAE=np.mean(np.abs(err)), RMSE=np.sqrt(np.mean(err ** 2)),
                r=stats.pearsonr(yt, yp)[0], bias=np.mean(err), slope=slope)


def boot_mae_ci(yt, yp, woman, B=N_BOOT):
    df = pd.DataFrame({"yt": yt, "yp": yp, "w": woman})
    ws = df["w"].unique()
    grp = {w: d for w, d in df.groupby("w")}
    vals = []
    for _ in range(B):
        s = pd.concat([grp[w] for w in rng.choice(ws, len(ws))])
        vals.append(np.mean(np.abs(s["yp"] - s["yt"])))
    return np.percentile(vals, [2.5, 97.5])

PRED = {}
results_clock = []


def run_clock(name, kind, Zdict, cellonly=False):
    log("model", name)
    if cellonly:
        Zd = C["detroit"]
        oof, pptb, oof_rep = nested(kind, Zd, Xcols=True)
        final = make_model(kind, Zd.loc[train_idx].values, y, groups)
        ext = {c: pd.Series(final.predict(C[c].values), index=C[c].index) for c in ["calgary", "newyork", "vdaart"]}
    else:
        Zd = Zdict["detroit"]
        oof, pptb, oof_rep = nested(kind, Zd)
        final = make_model(kind, Zd[train_idx].T.values, y, groups)
        ext = {c: pd.Series(final.predict(Zdict[c].T.values), index=Zdict[c].columns) for c in ["calgary", "newyork", "vdaart"]}
    PRED[name] = dict(detroit=pd.concat([oof, pptb]), **ext)
    rows = []
    m_int = metrics(y, oof)
    lo, hi = boot_mae_ci(y, oof.values, groups)
    rows.append(dict(model=name, cohort="Detroit (internal, nested CV)", **m_int, MAE_lo=lo, MAE_hi=hi))
    for c, lab in [("calgary", "Calgary (external)"), ("newyork", "New York (external)"), ("vdaart", "VDAART (external)")]:
        m = M[c]
        sel = m.index if c != "calgary" else m.index[m["outcome"] == "term"]
        mm = metrics(m.loc[sel, "ga"], ext[c][sel])
        lo, hi = boot_mae_ci(m.loc[sel, "ga"].values, ext[c][sel].values, m.loc[sel, "woman"].values)
        rows.append(dict(model=name, cohort=lab, **mm, MAE_lo=lo, MAE_hi=hi))
    results_clock.extend(rows)
    return final

final_main = run_clock("Elastic net (anchor-mapped)", "enet", Z)
run_clock("Elastic net (naive z-score)", "enet", Zn)
run_clock("Ridge, cell scores only", "ridge", None, cellonly=True)
final_cadj = run_clock("Elastic net (cell-adjusted)", "enet", Zc)
# ------------------------------------------------------------------ held-out anchor test (reviewer point 1)
def zmap_subset(c, anchor_idx):
    e, m = E[c], M[c].loc[anchor_idx]
    if c == "vdaart":
        a_c = m.index
        a_d = one_per_window(M["detroit"], windows=((m["ga"].min(), m["ga"].max(), m["ga"].median()),)).index
    else:
        a_c = one_per_window(m).index if c == "newyork" else m.index
        a_d = anchD.index
    mu_c, sd_c = stats_of(e, a_c)
    mu_d, sd_d = stats_of(E["detroit"], a_d)
    z = e.sub(mu_c, axis=0).div(sd_c, axis=0)
    return z.mul(sd_d / sdD, axis=0).add((mu_d - muD) / sdD, axis=0)


N_SPLIT = 200
held = []
for c in ["calgary", "newyork", "vdaart"]:
    m = M[c]
    women = m["woman"].unique()
    for s in range(N_SPLIT):
        r_ = np.random.default_rng(SEED + 1000 + s)
        aw = set(r_.choice(women, len(women) // 2, replace=False))
        a_idx = m.index[m["woman"].isin(aw)]
        ev = m[~m["woman"].isin(aw)]
        if c == "calgary":
            ev = ev[ev["outcome"] == "term"]
        z = zmap_subset(c, a_idx)
        p = final_main.predict(z[ev.index].T.values)
        held.append(dict(cohort=c, split=s, n_eval=len(ev),
                         MAE_clock=np.mean(np.abs(p - ev["ga"])),
                         MAE_anchor_mean=np.mean(np.abs(m.loc[a_idx, "ga"].mean() - ev["ga"])),
                         MAE_oracle_mean=np.mean(np.abs(ev["ga"].mean() - ev["ga"])),
                         r=stats.pearsonr(ev["ga"], p)[0]))
held = pd.DataFrame(held)
held.to_csv(os.path.join(RES, "tables", "heldout_anchor_splits.csv"), index=False)
held_sum = held.groupby("cohort").agg(MAE_clock=("MAE_clock", "mean"),
                                      MAE_clock_lo=("MAE_clock", lambda v: np.percentile(v, 2.5)),
                                      MAE_clock_hi=("MAE_clock", lambda v: np.percentile(v, 97.5)),
                                      MAE_anchor_mean=("MAE_anchor_mean", "mean"),
                                      MAE_oracle_mean=("MAE_oracle_mean", "mean"),
                                      r=("r", "mean"),
                                      frac_clock_better=("MAE_clock", lambda v: np.nan))
for c in held_sum.index:
    h = held[held.cohort == c]
    held_sum.loc[c, "frac_clock_better"] = np.mean(h["MAE_clock"] < h["MAE_anchor_mean"])
held_sum.to_csv(os.path.join(RES, "tables", "heldout_anchor_summary.csv"))
log("\n" + held_sum.round(2).to_string())

# own-cohort mean baseline (oracle: uses the evaluated women's true GA) for every cohort
base = []
for c, lab in [("detroit", "Detroit (internal, nested CV)"), ("calgary", "Calgary (external)"),
               ("newyork", "New York (external)"), ("vdaart", "VDAART (external)")]:
    g = md.loc[train_idx, "ga"] if c == "detroit" else (M[c].loc[M[c]["outcome"] == "term", "ga"] if c == "calgary" else M[c]["ga"])
    base.append(dict(cohort=lab, MAE_train_mean=np.mean(np.abs(g - y.mean())), MAE_own_mean=np.mean(np.abs(g - g.mean()))))
pd.DataFrame(base).to_csv(os.path.join(RES, "tables", "baseline_constant.csv"), index=False)

# cache for the permutation script
pd.to_pickle(dict(Zd=Z["detroit"][ALL_IDX], Zc=Z["calgary"], md=md.loc[ALL_IDX], mc=M["calgary"],
                  alpha=final_main.alpha_, l1=final_main.l1_ratio_),
             os.path.join(PROC, "perm_cache.pkl"))

clock_tab = pd.DataFrame(results_clock)
clock_tab.to_csv(os.path.join(RES, "tables", "clock_performance.csv"), index=False)
log("\n" + clock_tab.round(2).to_string())

# Calgary sPTB women for the main clock (accuracy among cases)
# ------------------------------------------------------------------ acceleration analyses
def accel_table(pred, cohort):
    m = M[cohort].copy()
    m["pred"] = pred.reindex(m.index)
    if cohort == "detroit":
        w = one_per_window(m)
    else:
        w = m.copy()
        w["window"] = np.where(w["timepoint"] == 1, "T1", "T2")
    out = []
    for win, d in w.groupby("window"):
        d = d.dropna(subset=["pred"]).copy()
        b = np.polyfit(d["ga"], d["pred"], 1)
        d["accel"] = d["pred"] - np.polyval(b, d["ga"])
        d["cohort"] = cohort
        out.append(d)
    return pd.concat(out)


def logit_or(d, extra=None):
    d = d.copy()
    yv = (d["outcome"] == "sPTB").astype(int).values
    X = d[["accel"]].copy()
    if extra is not None:
        X = pd.concat([X, extra.loc[d.index]], axis=1)
    X = sm.add_constant(X)
    f = sm.Logit(yv, X).fit(disp=0)
    b, se = f.params["accel"], f.bse["accel"]
    return b, se, f.pvalues["accel"]


def auc_ci(yv, s, B=N_BOOT):
    yv, s = np.asarray(yv), np.asarray(s)
    a = roc_auc_score(yv, s)
    v = []
    for _ in range(B):
        i = rng.integers(0, len(yv), len(yv))
        if len(set(yv[i])) < 2:
            continue
        v.append(roc_auc_score(yv[i], s[i]))
    return a, *np.percentile(v, [2.5, 97.5])


def accel_results(name, adjust_cells=False, min_days=None):
    rows, frames = [], []
    for cohort in ["detroit", "calgary"]:
        A = accel_table(PRED[name][cohort], cohort)
        if min_days is not None and cohort == "detroit":
            A = A[A["days_to_delivery"] >= min_days]
        frames.append(A)
        for win, d in A.groupby("window"):
            for comp, keep in [("sPTB vs term", ["sPTL", "PPROM", "term"]), ("PPROM vs term", ["PPROM", "term"]),
                               ("sPTL vs term", ["sPTL", "term"])]:
                dd = d[d["subtype"].isin(keep)]
                extra = C[cohort] if adjust_cells else None
                b, se, p = logit_or(dd, extra)
                yv = (dd["outcome"] == "sPTB").astype(int)
                a, alo, ahi = auc_ci(yv, dd["accel"])
                rho, prho = stats.spearmanr(dd["accel"], dd["ga_delivery"])
                rows.append(dict(model=name, cohort=cohort, window=win, comparison=comp,
                                 n_case=int(yv.sum()), n_term=int((1 - yv).sum()),
                                 mean_accel_case=dd.loc[yv == 1, "accel"].mean(),
                                 mean_accel_term=dd.loc[yv == 0, "accel"].mean(),
                                 logOR=b, se=se, OR=np.exp(b), OR_lo=np.exp(b - 1.96 * se), OR_hi=np.exp(b + 1.96 * se),
                                 p=p, AUC=a, AUC_lo=alo, AUC_hi=ahi, rho_GAdel=rho, p_rho=prho))
    R = pd.DataFrame(rows)
    # fixed-effect pooling of log OR across the two cohorts
    pooled = []
    for (win, comp), d in R.groupby(["window", "comparison"]):
        w = 1 / d["se"] ** 2
        b = np.sum(w * d["logOR"]) / w.sum(); se = np.sqrt(1 / w.sum())
        q = np.sum(w * (d["logOR"] - b) ** 2)
        i2 = max(0, (q - 1) / q) if q > 0 else 0
        pooled.append(dict(model=name, cohort="pooled (fixed effect)", window=win, comparison=comp,
                           n_case=d["n_case"].sum(), n_term=d["n_term"].sum(), logOR=b, se=se,
                           OR=np.exp(b), OR_lo=np.exp(b - 1.96 * se), OR_hi=np.exp(b + 1.96 * se),
                           p=2 * stats.norm.sf(abs(b / se)), I2=i2))
    return pd.concat([R, pd.DataFrame(pooled)], ignore_index=True), pd.concat(frames)

acc_main, A_main = accel_results("Elastic net (anchor-mapped)")
acc_sens14, _ = accel_results("Elastic net (anchor-mapped)", min_days=14)
acc_sens14["model"] += " | Detroit samples >=14 d before delivery"
acc_celladj_cov, _ = accel_results("Elastic net (anchor-mapped)", adjust_cells=True)
acc_celladj_cov["model"] += " | adjusted for cell scores"
acc_cadj, _ = accel_results("Elastic net (cell-adjusted)")
acc_naive, _ = accel_results("Elastic net (naive z-score)")
acc_all = pd.concat([acc_main, acc_sens14, acc_celladj_cov, acc_cadj, acc_naive], ignore_index=True)
acc_all.to_csv(os.path.join(RES, "tables", "acceleration.csv"), index=False)
A_main.to_csv(os.path.join(RES, "tables", "acceleration_samples_main.csv"))
log("\n" + acc_all[acc_all["comparison"] == "sPTB vs term"][["model", "cohort", "window", "n_case", "n_term", "OR", "OR_lo", "OR_hi", "p", "AUC"]].round(3).to_string())

# ------------------------------------------------------------------ pace of pregnancy
pace_rows = []
P = PRED["Elastic net (anchor-mapped)"]
mc = M["calgary"].copy(); mc["pred"] = P["calgary"]
pv = mc.pivot_table(index="woman", columns="timepoint", values=["pred", "ga"])
pv = pv.dropna()
pace_c = (pv[("pred", 2)] - pv[("pred", 1)]) / (pv[("ga", 2)] - pv[("ga", 1)])
out_c = mc.groupby("woman")["outcome"].first().loc[pace_c.index]
md2 = M["detroit"].copy(); md2["pred"] = P["detroit"]
s = md2[(md2["ga"] >= 14) & (md2["ga"] <= 34) & (md2["days_to_delivery"] >= 14)]
pace_d = s.groupby("woman").filter(lambda d: len(d) >= 3).groupby("woman").apply(lambda d: np.polyfit(d["ga"], d["pred"], 1)[0])
out_d = s.groupby("woman")["outcome"].first().loc[pace_d.index]
for cohort, pace, out in [("detroit", pace_d, out_d), ("calgary", pace_c, out_c)]:
    a, b = pace[out == "sPTB"], pace[out == "term"]
    t, p = stats.ttest_ind(a, b, equal_var=False)
    auc, lo, hi = auc_ci((out == "sPTB").astype(int).values, pace.values)
    pace_rows.append(dict(cohort=cohort, n_case=len(a), n_term=len(b), pace_case=a.mean(), pace_term=b.mean(),
                          sd_case=a.std(), sd_term=b.std(), diff=a.mean() - b.mean(), p=p, AUC=auc, AUC_lo=lo, AUC_hi=hi))
pace_tab = pd.DataFrame(pace_rows)
pace_tab.to_csv(os.path.join(RES, "tables", "pace.csv"), index=False)
pd.DataFrame({"pace": pd.concat([pace_d, pace_c]), "outcome": pd.concat([out_d, out_c]),
              "cohort": ["detroit"] * len(pace_d) + ["calgary"] * len(pace_c)}).to_csv(os.path.join(RES, "tables", "pace_women.csv"))
log("\n" + pace_tab.round(3).to_string())

# ------------------------------------------------------------------ clock genes and pathways
coef = pd.Series(final_main.coef_, index=genes)
nz = coef[coef != 0]
log("final model: alpha", final_main.alpha_, "l1_ratio", final_main.l1_ratio_, "non-zero genes", len(nz))
top = nz.reindex(nz.abs().sort_values(ascending=False).index)[:25]
pd.DataFrame({"entrez": top.index, "symbol": [SYM[g] for g in top.index], "coef_weeks_per_SD": top.values}).to_csv(
    os.path.join(RES, "tables", "clock_top_genes.csv"), index=False)
pd.DataFrame({"entrez": nz.index, "symbol": [SYM[g] for g in nz.index], "coef": nz.values}).to_csv(
    os.path.join(RES, "tables", "clock_all_genes.csv"), index=False)

hall = {}
for line in open(os.path.join(RAW, "h.all.entrez.gmt")):
    p = line.rstrip("\n").split("\t")
    hall[p[0].replace("HALLMARK_", "")] = set(p[2:]) & set(genes)
U = len(genes)
enr = []
for direction, gs in [("up with GA", set(nz[nz > 0].index)), ("down with GA", set(nz[nz < 0].index))]:
    for k, v in hall.items():
        x = len(gs & v)
        p = stats.hypergeom.sf(x - 1, U, len(v), len(gs))
        enr.append(dict(direction=direction, set=k, overlap=x, set_size=len(v), n_clock=len(gs),
                        fold=(x / len(gs)) / (len(v) / U) if len(v) else np.nan, p=p))
enr = pd.DataFrame(enr)
from statsmodels.stats.multitest import multipletests
enr["FDR"] = np.nan
for d in enr["direction"].unique():
    i = enr["direction"] == d
    enr.loc[i, "FDR"] = multipletests(enr.loc[i, "p"], method="fdr_bh")[1]
enr.sort_values("p").to_csv(os.path.join(RES, "tables", "hallmark_enrichment.csv"), index=False)
log("\n" + enr.sort_values("p").head(10).round(4).to_string())

# cell-score trajectories in Detroit term women
traj = []
for k in C["detroit"].columns:
    r, p = stats.spearmanr(md.loc[train_idx, "ga"], C["detroit"].loc[train_idx, k])
    traj.append(dict(cell=k, n_markers=len(MARK_E[k]), rho_GA=r, p=p))
pd.DataFrame(traj).to_csv(os.path.join(RES, "tables", "cell_trajectories.csv"), index=False)

# ------------------------------------------------------------------ save predictions & cohort summary
allpred = []
for name, d in PRED.items():
    for c, s in d.items():
        allpred.append(pd.DataFrame({"model": name, "cohort": c, "sample": s.index, "pred": s.values}))
pd.concat(allpred).to_csv(os.path.join(RES, "tables", "predictions.csv"), index=False)
for c in C:
    C[c].to_csv(os.path.join(RES, "tables", f"cellscores_{c}.csv"))

summ = []
for c in ["detroit", "calgary", "newyork", "vdaart"]:
    m = M[c]
    for o, d in m.groupby("subtype"):
        summ.append(dict(cohort=c, group=o, women=d["woman"].nunique(), samples=len(d),
                         ga_min=d["ga"].min(), ga_max=d["ga"].max(),
                         ga_del_median=d.groupby("woman")["ga_delivery"].first().median()))
pd.DataFrame(summ).to_csv(os.path.join(RES, "tables", "cohorts.csv"), index=False)
win_n = []
for c in ["detroit", "calgary"]:
    A = A_main[A_main["cohort"] == c]
    win_n.append(A.groupby(["window", "subtype"]).size().rename(c))
pd.concat(win_n, axis=1).to_csv(os.path.join(RES, "tables", "window_counts.csv"))
json.dump(dict(n_genes=len(genes), n_common=len(common), n_nonzero=int(len(nz)), alpha=float(final_main.alpha_),
               l1_ratio=float(final_main.l1_ratio_), n_repeats=N_REPEATS, seed=SEED,
               cadj_nonzero=int((final_cadj.coef_ != 0).sum())),
          open(os.path.join(RES, "run_info.json"), "w"), indent=1)
log("done")
