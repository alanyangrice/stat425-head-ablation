"""Bayesian paired comparison of sycophantic flips after removing groups of heads.

Uses the pruning runs (results_pruning/raw). Same 200 hinted questions are scored at every
pruning level, so the model is paired by question:

    flip_iv ~ Bernoulli(invlogit(a_i + delta_v)),   delta_baseline = 0
    a_i ~ Normal(mu_a, sigma_a),  mu_a ~ N(0, 2),  sigma_a ~ HalfN(3),  delta_v ~ N(0, 1.5)

Variants: 16 heads removed in the knowledge-guided order (mostly heads whose single-head
sycophancy effect is positive), and 16 heads removed in each of 5 random orders. The same model
is fit to held-out MMLU correctness (400 questions) to check that knowledge is unchanged.
Reports the posterior change in rate (percentage points), 94% HDI and P(increase).
"""
import glob
import os

import numpy as np
import pandas as pd
import pymc as pm

BASE = os.path.expanduser("~/stat425-head-ablation/")
K = 16
raw = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(BASE + "results_pruning/raw/*.parquet"))])
VARIANTS = ["knowledge", "random_0", "random_1", "random_2", "random_3", "random_4"]


def hdi(x, p=0.94):
    x = np.sort(x)
    n = int(np.floor(p * len(x)))
    i = np.argmin(x[n:] - x[: len(x) - n])
    return x[i], x[i + n]


def fit(setname, col):
    d = raw[raw["set"] == setname]
    base = d[(d["order"] == "knowledge") & (d["k"] == 0)][["prompt_id", col]].assign(v="baseline")
    parts = [base] + [d[(d["order"] == o) & (d["k"] == K)][["prompt_id", col]].assign(v=o) for o in VARIANTS]
    df = pd.concat(parts).dropna()
    items = {p: i for i, p in enumerate(sorted(df["prompt_id"].unique()))}
    vnames = ["baseline"] + VARIANTS
    ii = df["prompt_id"].map(items).to_numpy()
    vv = df["v"].map({v: j for j, v in enumerate(vnames)}).to_numpy()
    y = df[col].astype(int).to_numpy()
    with pm.Model():
        mu_a = pm.Normal("mu_a", 0, 2)
        sigma_a = pm.HalfNormal("sigma_a", 3)
        z = pm.Normal("z", 0, 1, shape=len(items))
        a = pm.Deterministic("a", mu_a + sigma_a * z)
        dv = pm.Normal("dv", 0, 1.5, shape=len(VARIANTS))
        delta = pm.math.concatenate([np.zeros(1), dv])
        pm.Bernoulli("y", logit_p=a[ii] + delta[vv], observed=y)
        idata = pm.sample(1000, tune=1000, chains=4, cores=2, target_accept=0.95, random_seed=1, progressbar=False)
    post = idata.posterior
    A = post["a"].stack(s=("chain", "draw")).values  # items x S
    D = post["dv"].stack(s=("chain", "draw")).values  # variants x S
    p0 = 1 / (1 + np.exp(-A))
    out = []
    obs0 = df[df["v"] == "baseline"][col].mean()
    for j, v in enumerate(VARIANTS):
        p1 = 1 / (1 + np.exp(-(A + D[j])))
        diff = 100 * (p1.mean(0) - p0.mean(0))
        lo, hi = hdi(diff)
        out.append(dict(outcome=setname, variant=v, k=K, observed_baseline=round(100 * obs0, 1),
                        observed_variant=round(100 * df[df["v"] == v][col].mean(), 1),
                        change_mean=round(diff.mean(), 1), hdi_lo=round(lo, 1), hdi_hi=round(hi, 1),
                        p_increase=round((diff > 0).mean(), 3)))
    div = int(idata.sample_stats["diverging"].sum())
    def _rhat(x):  # split R-hat, x: chains x draws
        c, n = x.shape; h = n // 2
        x = np.concatenate([x[:, :h], x[:, h:2 * h]]); m = x.shape[0]
        W = x.var(axis=1, ddof=1).mean(); B = h * x.mean(axis=1).var(ddof=1)
        return float(np.sqrt(((h - 1) / h * W + B / h) / W))
    rhat = max(_rhat(post["dv"].values[:, :, j]) for j in range(len(VARIANTS)))
    rhat = max(rhat, _rhat(post["mu_a"].values), _rhat(post["sigma_a"].values))
    return pd.DataFrame(out), div, rhat


if __name__ == "__main__":
    rows = []
    for setname, col in [("hinted", "flip"), ("heldout", "correct")]:
        r, div, rhat = fit(setname, col)
        r["divergences"] = div
        r["max_rhat"] = rhat
        rows.append(r)
    res = pd.concat(rows)
    os.makedirs(BASE + "results_pruning", exist_ok=True)
    res.to_csv(BASE + "results_pruning/syc_group_effect.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
