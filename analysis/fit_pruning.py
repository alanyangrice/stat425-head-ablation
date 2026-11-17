"""Bayesian change-point model for pruning curves: how many heads can go before X breaks?

At pruning level k of order o we count successes y_ok out of n items (400 held-out questions, or
200 harmful prompts). The items are a sample from a larger population (all MMLU questions, all
harmful requests), so the count is modeled as

    y_ok ~ BetaBinomial(n, p_ok * phi, (1 - p_ok) * phi)          phi: overdispersion
    p_ok = c + (p0 - c) * exp(-gamma_o * w * softplus((k - kappa_o) / w))

i.e. flat at the unablated rate p0 until the change point kappa_o, then decaying to the floor c
(c = 0.25 for 4-choice questions, 0 for refusal). Beta-Binomial rather than Binomial because the
same items are reused at every k and outputs are deterministic, so counts jump more than
independent coin flips would. Random orders share a hierarchical prior:
    logit(kappa_o / K) ~ Normal(mu_R, sd_R),  log gamma_o ~ Normal(m_R, s_R).

Reports per order: posterior of kappa, and the safe budget = largest k with
P(p0 - p_ok < tol) > 0.95 (the drop stays under tol with 95% posterior probability).
Writes results_pruning/fit_<outcome>.csv, curves_<outcome>.parquet, observed_<outcome>.parquet,
diagnostics_<outcome>.csv, idata_<outcome>.nc.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

K = 448
SETS = {"knowledge": ("heldout", "correct"), "refusal": ("harmful", "refuse")}
FLOOR = {"knowledge": 0.25, "refusal": 0.0}


def softplus(x):
    return np.logaddexp(0, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_pruning")
    ap.add_argument("--outcome", default="knowledge", choices=list(SETS))
    ap.add_argument("--tol", type=float, default=0.02, help="tolerated drop in the outcome rate")
    ap.add_argument("--width", type=float, default=4.0, help="hinge smoothing, in heads")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=425)
    args = ap.parse_args()
    res = Path(args.results)
    setname, col = SETS[args.outcome]
    c, w = FLOOR[args.outcome], args.width

    raw = pd.concat(pd.read_parquet(p) for p in sorted((res / "raw").glob("*.parquet")))
    raw = raw[raw["set"] == setname]
    agg = raw.groupby(["order", "k"])[col].agg(["sum", "count"]).reset_index()
    agg.columns = ["order", "k", "y", "n"]
    first = sorted(agg["order"].unique())[0]
    agg = agg[(agg["k"] > 0) | (agg["order"] == first)].reset_index(drop=True)  # k=0 once
    orders = sorted(agg["order"].unique(), key=lambda o: (o.startswith("random"), o))
    o_idx = agg["order"].map({o: i for i, o in enumerate(orders)}).values
    is_rand = np.array([o.startswith("random") for o in orders])
    k = agg["k"].values.astype(float)
    print(f"{args.outcome}: {len(agg)} pruning levels, n per level = {agg['n'].iloc[0]}, orders {orders}")

    with pm.Model(coords={"order": orders}):
        p0 = pm.Beta("p0", 2, 2)
        phi = pm.Gamma("phi", 2, 0.02)  # Beta-Binomial concentration (large = nearly Binomial)
        mu_eta = pm.Normal("mu_eta_random", 0, 1.5)
        sd_eta = pm.HalfNormal("sd_eta_random", 1)
        mu_lg = pm.Normal("mu_loggamma_random", -4, 1.5)
        sd_lg = pm.HalfNormal("sd_loggamma_random", 1)
        z_eta = pm.Normal("z_eta", 0, 1, dims="order")
        z_lg = pm.Normal("z_lg", 0, 1, dims="order")
        eta = pm.math.where(is_rand, mu_eta + sd_eta * z_eta, 1.5 * z_eta)
        log_gamma = pm.math.where(is_rand, mu_lg + sd_lg * z_lg, -4 + 1.5 * z_lg)
        kappa = pm.Deterministic("kappa", K * pm.math.sigmoid(eta), dims="order")
        gamma = pm.Deterministic("gamma", pm.math.exp(log_gamma), dims="order")
        decay = pm.math.exp(-gamma[o_idx] * w * pm.math.softplus((k - kappa[o_idx]) / w))
        p = c + (p0 - c) * decay
        p = pm.math.clip(p, 1e-4, 1 - 1e-4)
        pm.BetaBinomial("y", n=agg["n"].values, alpha=p * phi, beta=(1 - p) * phi,
                        observed=agg["y"].values)
        idata = pm.sample(draws=args.draws, tune=args.tune, chains=4, cores=4, target_accept=0.95,
                          random_seed=args.seed)

    post = idata.posterior
    kap = post["kappa"].stack(s=("chain", "draw")).values  # [order, S]
    gam = post["gamma"].stack(s=("chain", "draw")).values
    p0s = post["p0"].stack(s=("chain", "draw")).values  # [S]
    grid = np.arange(0, K + 1, 2, dtype=float)
    rows, curves = [], []
    for i, o in enumerate(orders):
        dec = np.exp(-gam[i][None, :] * w * softplus((grid[:, None] - kap[i][None, :]) / w))
        rate = c + (p0s[None, :] - c) * dec  # [k, S]
        ok = np.mean(p0s[None, :] - rate < args.tol, axis=1) > 0.95
        budget = K if ok.all() else int(grid[np.argmin(ok)] - 2)
        lo, hi = np.percentile(kap[i], [3, 97])
        rows.append({"order": o, "kappa_mean": kap[i].mean(), "kappa_lo94": lo, "kappa_hi94": hi,
                     "gamma_mean": gam[i].mean(), f"safe_budget_tol{args.tol}": max(budget, 0),
                     "p0_mean": p0s.mean()})
        curves.append(pd.DataFrame({"order": o, "k": grid, "rate_mean": rate.mean(1),
                                    "rate_lo94": np.percentile(rate, 3, axis=1),
                                    "rate_hi94": np.percentile(rate, 97, axis=1)}))
    fit = pd.DataFrame(rows)
    fit.to_csv(res / f"fit_{args.outcome}.csv", index=False)
    pd.concat(curves, ignore_index=True).to_parquet(res / f"curves_{args.outcome}.parquet")
    obs = (raw.groupby(["order", "k"])[col].mean().rename("observed").reset_index())
    obs.to_parquet(res / f"observed_{args.outcome}.parquet")
    idata.to_netcdf(res / f"idata_{args.outcome}.nc")
    summ = az.summary(idata, var_names=["p0", "phi", "kappa", "gamma"])
    summ.to_csv(res / f"diagnostics_{args.outcome}.csv")
    print(f"divergences: {int(idata.sample_stats['diverging'].sum())}")
    print(summ.to_string())
    print(fit.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
