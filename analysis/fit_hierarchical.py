"""Hierarchical Bayesian model of head-ablation effects (one behavior at a time).

    y_{j,i} = beta_j + u_i + eps_{j,i},      eps ~ Normal(0, sigma)
    beta_j  = mu_{layer(j)} + head deviation (Normal prior, or horseshoe with --prior horseshoe)
    u_i     ~ Normal(0, sigma_u)             prompt-level sensitivity

y is the ablation effect divided by the SD of that behavior's baseline scores, so effects are on a
comparable scale across behaviors. Writes a per-head table with posterior mean, 94% HDI,
P(beta < -delta), P(beta > delta), and the naive (no pooling) mean for comparison.

TODO (planned): joint bivariate model of sycophancy and refusal effects with correlation rho.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm


def hdi(samples: np.ndarray, prob: float = 0.94) -> np.ndarray:
    """Highest-density interval per row of samples [n_params, n_draws] -> [n_params, 2]."""
    x = np.sort(samples, axis=1)
    n = x.shape[1]
    k = int(np.floor(prob * n))
    widths = x[:, k:] - x[:, :n - k]
    lo = widths.argmin(axis=1)
    rows = np.arange(x.shape[0])
    return np.stack([x[rows, lo], x[rows, lo + k]], axis=1)


def load(results: Path, behavior: str, max_prompts: int | None, seed: int):
    df = pd.concat([pd.read_parquet(p) for p in sorted((results / "raw").glob("layer_*.parquet"))])
    df = df[df["behavior"] == behavior].copy()
    if max_prompts:
        keep = pd.Series(df["prompt_id"].unique()).sample(
            min(max_prompts, df["prompt_id"].nunique()), random_state=seed)
        df = df[df["prompt_id"].isin(keep)]
    base = pd.read_parquet(results / "baseline.parquet")
    scale = base.loc[base["behavior"] == behavior, "baseline"].std()
    df["y"] = df["effect"] / scale
    return df, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--behavior", default="sycophancy",
                    choices=["sycophancy", "refusal_harmful", "refusal_harmless"])
    ap.add_argument("--prior", default="normal", choices=["normal", "horseshoe"])
    ap.add_argument("--delta", type=float, default=0.1, help="meaningful effect, in baseline SDs")
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--loo", action="store_true", help="store log-likelihood and report PSIS-LOO")
    ap.add_argument("--seed", type=int, default=425)
    args = ap.parse_args()

    res = Path(args.results)
    df, scale = load(res, args.behavior, args.max_prompts, args.seed)
    heads = df[["layer", "head"]].drop_duplicates().sort_values(["layer", "head"]).reset_index(drop=True)
    heads["j"] = np.arange(len(heads))
    df = df.merge(heads, on=["layer", "head"])
    layer_codes, layers = pd.factorize(heads["layer"], sort=True)
    prompt_idx, prompts = pd.factorize(df["prompt_id"])
    print(f"{args.behavior}: {len(df)} rows, {len(heads)} heads, {len(prompts)} prompts, "
          f"{len(layers)} layers, scale={scale:.3f}")

    coords = {"head": heads["j"].values, "layer": layers.values, "prompt": prompts.values}
    with pm.Model(coords=coords) as m:
        mu_layer = pm.Normal("mu_layer", 0.0, 0.5, dims="layer")
        z = pm.Normal("z", 0.0, 1.0, dims="head")
        if args.prior == "normal":
            tau = pm.HalfNormal("tau", 0.5)
            dev = tau * z
        else:  # horseshoe: most heads ~0, a few large
            tau_g = pm.HalfCauchy("tau_global", 0.1)
            lam = pm.HalfCauchy("lambda", 1.0, dims="head")
            dev = tau_g * lam * z
        beta = pm.Deterministic("beta", mu_layer[layer_codes] + dev, dims="head")
        sigma_u = pm.HalfNormal("sigma_u", 0.5)
        u = pm.Normal("u", 0.0, sigma_u, dims="prompt")
        sigma = pm.HalfNormal("sigma", 1.0)
        pm.Normal("y", beta[df["j"].values] + u[prompt_idx], sigma, observed=df["y"].values)
        idata = pm.sample(draws=args.draws, tune=args.tune, chains=4, cores=4,
                          target_accept=0.9, random_seed=args.seed,
                          idata_kwargs={"log_likelihood": args.loo})

    post = idata.posterior["beta"].stack(s=("chain", "draw")).values  # [head, samples]
    iv = hdi(post, 0.94)
    naive = df.groupby("j")["y"].agg(["mean", "sem"])
    out = heads.assign(
        post_mean=post.mean(1), hdi_low=iv[:, 0], hdi_high=iv[:, 1],
        p_below_neg_delta=(post < -args.delta).mean(1), p_above_delta=(post > args.delta).mean(1),
        naive_mean=naive["mean"].values, naive_sem=naive["sem"].values)
    tag = f"{args.behavior}_{args.prior}"
    out.sort_values("post_mean").to_csv(res / f"heads_{tag}.csv", index=False)
    idata.to_netcdf(res / f"idata_{tag}.nc")
    print(az.summary(idata, var_names=["mu_layer", "sigma_u", "sigma"]).to_string())
    print(f"divergences: {int(idata.sample_stats['diverging'].sum())}")
    if args.loo:
        print(az.loo(idata))
    print(out.sort_values("post_mean").head(10).to_string(index=False))


if __name__ == "__main__":
    main()
