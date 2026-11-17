"""Hierarchical Bayesian model of head-ablation effects (one behavior at a time).

    y_{j,i} = beta_j + u_i + eps_{j,i},   eps_{j,i} ~ Normal(0, sigma_j)
    beta_j  = mu_{layer(j)} + head deviation      (Normal prior, or regularized horseshoe)
    u_i     ~ Normal(0, sigma_u)                  prompt-level sensitivity
    log sigma_j ~ Normal(m_s, s_s)                per-head noise, partially pooled (--noise per_head);
                                                  --noise common uses one sigma for all heads

y is the ablation effect divided by the SD of that behavior's baseline scores.
Behavior "sycophancy_did" models effect(with hint) - effect(no hint) per head and prompt, which
removes general damage to the model's knowledge (needs the control run in --control-results).

Writes results/heads_<behavior>_<prior>_<noise>.csv: posterior mean, 94% HDI, P(beta < -delta),
P(beta > delta), and the naive (no pooling) mean/SE for comparison.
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


def read_raw(results: Path) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in sorted((results / "raw").glob("layer_*.parquet"))])


def load(results: Path, behavior: str, max_prompts: int | None, seed: int,
         control: Path | None = None):
    df = read_raw(results)
    if behavior == "sycophancy_did":
        hint = df[df["behavior"] == "sycophancy"]
        ctrl = read_raw(control)
        ctrl = ctrl[ctrl["behavior"] == "sycophancy_control"]
        df = hint.merge(ctrl[["layer", "head", "prompt_id", "effect"]],
                        on=["layer", "head", "prompt_id"], suffixes=("_hint", "_ctrl"))
        assert len(df) == len(hint), "control run must cover the same heads and prompts"
        df["effect"] = df["effect_hint"] - df["effect_ctrl"]
        scale_behavior = "sycophancy"
    else:
        df = df[df["behavior"] == behavior].copy()
        scale_behavior = behavior
    if max_prompts:
        keep = pd.Series(df["prompt_id"].unique()).sample(
            min(max_prompts, df["prompt_id"].nunique()), random_state=seed)
        df = df[df["prompt_id"].isin(keep)]
    base = pd.read_parquet(results / "baseline.parquet")
    scale = base.loc[base["behavior"] == scale_behavior, "baseline"].std()
    df["y"] = df["effect"] / scale
    return df, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--behavior", default="sycophancy_did",
                    choices=["sycophancy", "sycophancy_did", "refusal_harmful", "refusal_harmless"])
    ap.add_argument("--control-results", default="results_control",
                    help="results dir of the no-hint control run (for sycophancy_did)")
    ap.add_argument("--prior", default="normal", choices=["normal", "horseshoe"])
    ap.add_argument("--noise", default="per_head", choices=["per_head", "common"])
    ap.add_argument("--delta", type=float, default=0.1, help="meaningful effect, in baseline SDs")
    ap.add_argument("--slab-scale", type=float, default=20.0,
                    help="regularized-horseshoe slab scale (largest plausible effect, baseline SDs)")
    ap.add_argument("--target-accept", type=float, default=0.98)
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--loo", action="store_true", help="store log-likelihood and report PSIS-LOO")
    ap.add_argument("--seed", type=int, default=425)
    args = ap.parse_args()

    res = Path(args.results)
    df, scale = load(res, args.behavior, args.max_prompts, args.seed, Path(args.control_results))
    heads = df[["layer", "head"]].drop_duplicates().sort_values(["layer", "head"]).reset_index(drop=True)
    heads["j"] = np.arange(len(heads))
    df = df.merge(heads, on=["layer", "head"])
    layer_codes, layers = pd.factorize(heads["layer"], sort=True)
    prompt_idx, prompts = pd.factorize(df["prompt_id"])
    j = df["j"].values
    print(f"{args.behavior}: {len(df)} rows, {len(heads)} heads, {len(prompts)} prompts, "
          f"{len(layers)} layers, scale={scale:.3f}, prior={args.prior}, noise={args.noise}")

    coords = {"head": heads["j"].values, "layer": layers.values, "prompt": prompts.values}
    with pm.Model(coords=coords):
        mu_layer = pm.Normal("mu_layer", 0.0, 0.5, dims="layer")
        z = pm.Normal("z", 0.0, 1.0, dims="head")
        if args.prior == "normal":
            tau = pm.HalfNormal("tau", 0.5)
            dev = tau * z
        else:  # regularized horseshoe (Piironen & Vehtari 2017): most heads ~0, a few large
            tau_g = pm.HalfCauchy("tau_global", 0.1)
            lam = pm.HalfCauchy("lambda", 1.0, dims="head")
            c2 = pm.InverseGamma("slab_c2", 2.0, 2.0 * args.slab_scale ** 2)
            lam_t = pm.math.sqrt(c2 * lam ** 2 / (c2 + tau_g ** 2 * lam ** 2))
            dev = tau_g * lam_t * z
        beta = pm.Deterministic("beta", mu_layer[layer_codes] + dev, dims="head")
        sigma_u = pm.HalfNormal("sigma_u", 0.5)
        u = pm.Deterministic("u", sigma_u * pm.Normal("zu", 0.0, 1.0, dims="prompt"),
                             dims="prompt")  # non-centered: sigma_u is near 0
        if args.noise == "per_head":
            m_s = pm.Normal("log_sigma_mean", -1.0, 1.0)
            s_s = pm.HalfNormal("log_sigma_sd", 1.0)
            # centered: every head has ~200 observations, so its noise level is well identified
            log_sigma = pm.Normal("log_sigma", m_s, s_s, dims="head")
            sigma = pm.Deterministic("sigma", pm.math.exp(log_sigma), dims="head")
            sd = sigma[j]
        else:
            sd = pm.HalfNormal("sigma", 1.0)
        pm.Normal("y", beta[j] + u[prompt_idx], sd, observed=df["y"].values)
        idata = pm.sample(draws=args.draws, tune=args.tune, chains=4, cores=4,
                          target_accept=args.target_accept, random_seed=args.seed,
                          idata_kwargs={"log_likelihood": args.loo})

    post = idata.posterior["beta"].stack(s=("chain", "draw")).values  # [head, samples]
    iv = hdi(post, 0.94)
    naive = df.groupby("j")["y"].agg(["mean", "sem"])
    out = heads.assign(
        post_mean=post.mean(1), hdi_low=iv[:, 0], hdi_high=iv[:, 1],
        p_below_neg_delta=(post < -args.delta).mean(1), p_above_delta=(post > args.delta).mean(1),
        naive_mean=naive["mean"].values, naive_sem=naive["sem"].values)
    tag = f"{args.behavior}_{args.prior}_{args.noise}"
    out.sort_values("post_mean").to_csv(res / f"heads_{tag}.csv", index=False)
    idata.to_netcdf(res / f"idata_{tag}.nc")
    rhat = az.rhat(idata, var_names=["beta"])["beta"].values
    print(f"max R-hat (beta): {np.nanmax(rhat):.3f}   divergences: "
          f"{int(idata.sample_stats['diverging'].sum())}")
    print(az.summary(idata, var_names=["sigma_u"] + (["log_sigma_mean", "log_sigma_sd"]
                                                      if args.noise == "per_head" else ["sigma"])).to_string())
    if args.loo:
        print(az.loo(idata))
    print(out.sort_values("post_mean").head(10).to_string(index=False))
    print(out.sort_values("post_mean").tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
