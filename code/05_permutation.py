"""Step 5: full-pipeline permutation test for the pooled acceleration-sPTB association.

Each permutation shuffles outcome labels between Detroit women, retrains the clock on the
pseudo-term women with the same grouped out-of-fold scoring (penalty fixed at the tuned value),
recomputes acceleration, shuffles Calgary labels between women, and recomputes the pooled
fixed-effect z statistic. The observed statistic is computed with the identical pipeline.
"""
import os, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results", "tables")
B = int(os.environ.get("N_PERM", 1000))
N_REP = int(os.environ.get("N_REP", 5))  # same five repeats as the main analysis
SEED = 20261204
c = pd.read_pickle(os.path.join(PROC, "perm_cache.pkl"))
Xd = c["Zd"].T.values
md, mc = c["md"].copy(), c["mc"].copy()
W = md["woman"].values
GA = md["ga"].values
women = md["woman"].unique()
is_case_w = md.groupby("woman")["outcome"].first().loc[women].eq("sPTB").values


def model():
    return ElasticNet(alpha=c["alpha"], l1_ratio=c["l1"], max_iter=3000, tol=1e-3)


def windows(meta):
    out = []
    for lo, hi, mid, lab in [(17, 23, 20, "T1"), (27, 33, 30, "T2")]:
        s = meta[(meta["ga"] >= lo) & (meta["ga"] <= hi)].copy()
        s["d"] = (s["ga"] - mid).abs()
        s = s.sort_values("d").groupby("woman").head(1)
        s["window"] = lab
        out.append(s)
    return pd.concat(out)


def logor(d):
    X = sm.add_constant(d[["accel"]])
    f = sm.Logit(d["case"].astype(int).values, X).fit(disp=0)
    return f.params["accel"], f.bse["accel"]


def accel(meta, pred):
    meta = meta.assign(pred=pred)
    out = []
    for win, d in meta.groupby("window"):
        b = np.polyfit(d["ga"], d["pred"], 1)
        out.append(d.assign(accel=d["pred"] - np.polyval(b, d["ga"])))
    return pd.concat(out)


# Calgary acceleration from a clock refitted on the real Detroit term women (fixed across permutations)
term_mask = (md["outcome"] == "term").values
final = model().fit(Xd[term_mask], GA[term_mask])
mc["window"] = np.where(mc["timepoint"] == 1, "T1", "T2")
mc = accel(mc, final.predict(c["Zc"][mc.index].T.values))
cw = mc["woman"].unique()
c_case_w = mc.groupby("woman")["outcome"].first().loc[cw].eq("sPTB").values


def stat(case_w_detroit, case_w_calgary, seed=SEED):
    case_map = dict(zip(women, case_w_detroit))
    is_case = np.array([case_map[w] for w in W])
    pred = np.zeros(len(md))
    for r in range(N_REP):
        for tr, te in GroupKFold(n_splits=5, shuffle=True, random_state=seed + r).split(Xd, GA, W):
            trt = tr[~is_case[tr]]
            pred[te] += model().fit(Xd[trt], GA[trt]).predict(Xd[te]) / N_REP
    d = windows(md.assign(case=is_case))
    d = accel(d, pd.Series(pred, index=md.index).loc[d.index].values)
    cmap = dict(zip(cw, case_w_calgary))
    k = mc.assign(case=mc["woman"].map(cmap))
    res = {}
    for win in ["T1", "T2"]:
        b1, s1 = logor(d[d["window"] == win])
        b2, s2 = logor(k[k["window"] == win])
        w1, w2 = 1 / s1 ** 2, 1 / s2 ** 2
        b = (w1 * b1 + w2 * b2) / (w1 + w2)
        res[win] = (b, b / np.sqrt(1 / (w1 + w2)))
    return res


obs = stat(is_case_w, c_case_w)
print("observed", {k: (np.exp(v[0]).round(3), round(v[1], 3)) for k, v in obs.items()}, flush=True)


def one(i):
    r = np.random.default_rng(SEED + 5000 + i)
    s = stat(r.permutation(is_case_w), r.permutation(c_case_w))
    return s["T1"][1], s["T2"][1]

def chunk(ids):
    return [one(i) for i in ids]

parts = Parallel(n_jobs=8)(delayed(chunk)(ids) for ids in np.array_split(np.arange(B), 8))
null = np.array([z for p in parts for z in p])
rows = []
for j, win in enumerate(["T1", "T2"]):
    z0 = obs[win][1]
    rows.append(dict(window=win, OR_obs=np.exp(obs[win][0]), z_obs=z0, n_perm=B,
                     p_two_sided=(1 + np.sum(np.abs(null[:, j]) >= abs(z0))) / (1 + B),
                     p_one_sided=(1 + np.sum(null[:, j] >= z0)) / (1 + B),
                     null_z_97_5=np.percentile(null[:, j], 97.5)))
out = pd.DataFrame(rows)
out["n_repeats"] = N_REP
out.to_csv(os.path.join(RES, "permutation.csv"), index=False)
pd.DataFrame(null, columns=["z_T1", "z_T2"]).to_csv(os.path.join(RES, "permutation_null.csv"), index=False)
print(out.round(4).to_string())
