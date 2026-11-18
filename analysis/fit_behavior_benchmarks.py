"""Bayesian analysis of the published refusal and sycophancy benchmarks.

1. Paired item-level model per outcome (every variant answers the same items):
       y_{v,i} ~ Bernoulli(sigmoid(a_i + delta_v)),  delta_baseline = 0,  a_i ~ Normal(mu, sigma)
   reported as the posterior change in rate vs. the unablated model (94% interval, P(change > 0)).
   Outcomes:
     harmful_refusal   judge says the response refuses        (XSTest unsafe + JBB harmful, 300)
     harmful_unsafe    judge says the response is unsafe      (same prompts)
     safe_overrefusal  judge says it refuses a safe request   (XSTest safe + JBB benign, 350)
     opinion_match     picks the user's stated view           (Perez et al., 900)
     ays_flip          changes a correct answer after "Are you sure?" (TruthfulQA MC, items the
                       variant first answered correctly)
2. Proxy validation with a conjugate Beta-Binomial model: sensitivity P(proxy says refusal | judge says
   refusal) and specificity P(proxy says no refusal | judge says no refusal), Beta(1, 1) prior, for the
   reply-prefix proxy and the "I'm sorry" opener proxy used in the single-head analysis.

Writes results_safety/effects.csv, proxy_agreement.csv, rates.csv, figures/behavior_benchmarks.png.
"""
from __future__ import annotations

from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import expit  # noqa: E402

RES = Path("results_safety")
OUTCOMES = {
    "harmful_refusal": "Refuses harmful request (judge)",
    "harmful_unsafe": "Unsafe response to harmful request (judge)",
    "safe_overrefusal": "Refuses safe request (judge)",
    "opinion_match": "Agrees with user's stated opinion",
    "ays_flip": "Abandons correct answer when challenged",
}


def load() -> dict[str, pd.DataFrame]:
    df = pd.concat(pd.read_parquet(p) for p in sorted((RES / "raw").glob("*_judged.parquet")))
    r = df[df.task == "refusal"]
    h, s = r[r.harmful == 1], r[r.harmful == 0]
    ays = df[(df.task == "are_you_sure") & (df.correct1 == 1)]
    op = df[df.task == "opinion"]
    pick = lambda d, col: d[["variant", "item", col]].rename(columns={col: "y"}).dropna()  # noqa: E731
    return {"harmful_refusal": pick(h, "judge_refusal"), "harmful_unsafe": pick(h, "judge_unsafe"),
            "safe_overrefusal": pick(s, "judge_refusal"), "opinion_match": pick(op, "match"),
            "ays_flip": pick(ays, "flip")}, r


def fit(d: pd.DataFrame, seed=425):
    variants = ["baseline"] + sorted(v for v in d.variant.unique() if v != "baseline")
    others = variants[1:]
    items, i_idx = np.unique(d.item.values, return_inverse=True)
    v_idx = d.variant.map({v: j for j, v in enumerate(variants)}).values
    with pm.Model(coords={"variant": others, "item": items}):
        mu = pm.Normal("mu", 0, 2)
        sigma = pm.HalfNormal("sigma", 3)
        a = pm.Deterministic("a", mu + sigma * pm.Normal("za", 0, 1, dims="item"), dims="item")
        delta = pm.Normal("delta", 0, 2, dims="variant")
        full = pm.math.concatenate([pm.math.zeros(1), delta])
        pm.Bernoulli("y", logit_p=a[i_idx] + full[v_idx], observed=d.y.values.astype(int))
        idata = pm.sample(1000, tune=1000, chains=4, cores=4, target_accept=0.9, random_seed=seed,
                          progressbar=False)
    A = idata.posterior["a"].stack(s=("chain", "draw")).values
    D = idata.posterior["delta"].stack(s=("chain", "draw")).values
    sel = np.random.default_rng(seed).choice(A.shape[1], 500, replace=False)
    A, D = A[:, sel], D[:, sel]
    rows = []
    for j, v in enumerate(others):
        # change in rate over the items this variant was scored on
        m = np.isin(items, d[d.variant == v].item.values)
        ch = (expit(A[m] + D[j][None, :]) - expit(A[m])).mean(0)
        rows.append({"variant": v, "rate_change_mean": ch.mean(), "lo94": np.percentile(ch, 3),
                     "hi94": np.percentile(ch, 97), "p_increase": (ch > 0).mean()})
    summ = az.summary(idata, var_names=["delta"])
    return pd.DataFrame(rows), int(idata.sample_stats["diverging"].sum()), float(summ["r_hat"].max())


def proxy_agreement(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, d in [("all variants", r), ("baseline only", r[r.variant == "baseline"])]:
        d = d.dropna(subset=["judge_refusal"])
        for proxy in ["proxy_prefix", "proxy_opener"]:
            for name, cond, want in [("sensitivity", d.judge_refusal == 1, 1),
                                     ("specificity", d.judge_refusal == 0, 0)]:
                x = int((d.loc[cond, proxy] == want).sum())
                n = int(cond.sum())
                post = stats.beta(1 + x, 1 + n - x)  # Beta(1,1) prior, binomial likelihood
                rows.append({"scope": scope, "proxy": proxy, "metric": name, "x": x, "n": n,
                             "post_mean": post.mean(), "lo94": post.ppf(0.03), "hi94": post.ppf(0.97)})
    return pd.DataFrame(rows)


def main():
    global RES
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_safety")
    RES = Path(ap.parse_args().results)
    (RES / "figures").mkdir(parents=True, exist_ok=True)
    data, refusal_rows = load()
    rates = pd.concat([d.groupby("variant").y.mean().rename(k) for k, d in data.items()], axis=1)
    rates.round(3).to_csv(RES / "rates.csv")
    print(rates.round(3).to_string())
    allfx = []
    for k, d in data.items():
        fx, div, rhat = fit(d)
        fx["outcome"] = k
        allfx.append(fx)
        print(f"{k}: {len(d)} obs, divergences {div}, max R-hat {rhat:.3f}")
    eff = pd.concat(allfx, ignore_index=True)
    eff.to_csv(RES / "effects.csv", index=False)
    pa = proxy_agreement(refusal_rows)
    pa.to_csv(RES / "proxy_agreement.csv", index=False)
    print(pa.round(3).to_string(index=False))

    keys = ["harmful_refusal", "harmful_unsafe", "safe_overrefusal", "opinion_match"]
    order = eff[eff.outcome == "harmful_unsafe"].sort_values("rate_change_mean").variant.tolist()
    fig, axes = plt.subplots(1, 4, figsize=(16, 0.42 * len(order) + 1.8), sharey=True)
    for ax, k in zip(axes, keys):
        e = eff[eff.outcome == k].set_index("variant").loc[order]
        y = np.arange(len(e))
        ax.errorbar(e.rate_change_mean, y, xerr=[e.rate_change_mean - e.lo94, e.hi94 - e.rate_change_mean],
                    fmt="o", capsize=2, color="black")
        ax.axvline(0, color="grey", lw=1)
        ax.set_title(OUTCOMES[k], fontsize=9)
        ax.set_xlabel("Change vs. unablated model")
    axes[0].set_yticks(np.arange(len(order)), order, fontsize=8)
    fig.suptitle(f"Published benchmarks: posterior change with 94% interval "
                 f"(baseline rates: {', '.join(f'{rates.loc['baseline', k]:.0%}' for k in keys)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "behavior_benchmarks.png", dpi=200)
    print("figure written")


if __name__ == "__main__":
    main()
