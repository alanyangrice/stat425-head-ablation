"""Paired Bayesian comparison of ablated variants on standard benchmarks, with a ROPE.

Every variant answers the same items, so for item i of benchmark t:

    logit P(variant v correct on i) = a_i + delta_{v,t}        delta_{baseline,t} = 0
    a_i ~ Normal(mu_a, sigma_a)                                 item difficulty
    delta_{v,t} = mu_v + tau * z_{v,t}                          variant effect, pooled across benchmarks

Items every variant gets right (or wrong) only inform a_i; the variant effects are driven by items
where variants disagree, so this is a Bayesian, multi-benchmark version of McNemar's paired test.

"No effect on knowledge" is judged with a region of practical equivalence (ROPE; Kruschke 2018):
for each variant we report the posterior change in accuracy vs. baseline (overall = average over
benchmarks, and per benchmark) and P(|change| < rope), P(change < -rope).

Writes results_bench/effects.csv, effects_by_task.csv, idata.nc, figures/benchmarks.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402
from scipy.special import expit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_bench")
    ap.add_argument("--rope", type=float, default=0.01, help="half-width of ROPE on accuracy")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=425)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    res = Path(args.results)
    (res / "figures").mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        forest(pd.read_csv(res / "effects.csv"), None, args.rope, res / "figures" / "benchmarks.png")
        return

    df = pd.concat(pd.read_parquet(p) for p in sorted((res / "raw").glob("*.parquet")))
    df["item"] = df["subtask"] + ":" + df["doc_id"].astype(str)
    variants = ["baseline"] + sorted(v for v in df["variant"].unique() if v != "baseline")
    others = variants[1:]
    tasks = sorted(df["task"].unique())
    items, i_idx = np.unique(df["item"].values, return_inverse=True)
    item_task = pd.Series(df["task"].values, index=df["item"].values).groupby(level=0).first()
    it_task = np.array([tasks.index(item_task[i]) for i in items])
    v_idx = df["variant"].map({v: j for j, v in enumerate(variants)}).values
    t_idx = df["task"].map({t: j for j, t in enumerate(tasks)}).values
    print(f"{len(df)} answers, {len(items)} items, {len(variants)} variants, tasks {tasks}")

    with pm.Model(coords={"variant": others, "task": tasks, "item": items}):
        mu_a = pm.Normal("mu_a", 0, 2)
        sigma_a = pm.HalfNormal("sigma_a", 3)
        a = pm.Deterministic("a", mu_a + sigma_a * pm.Normal("za", 0, 1, dims="item"), dims="item")
        mu_v = pm.Normal("mu_v", 0, 1, dims="variant")
        tau = pm.HalfNormal("tau", 0.5)
        z = pm.Normal("z", 0, 1, dims=("variant", "task"))
        delta = pm.Deterministic("delta", mu_v[:, None] + tau * z, dims=("variant", "task"))
        full = pm.math.concatenate([pm.math.zeros((1, len(tasks))), delta], axis=0)  # baseline row = 0
        pm.Bernoulli("y", logit_p=a[i_idx] + full[v_idx, t_idx], observed=df["correct"].values)
        idata = pm.sample(draws=args.draws, tune=args.tune, chains=4, cores=4, target_accept=0.9,
                          random_seed=args.seed)

    post = idata.posterior
    A = post["a"].stack(s=("chain", "draw")).values  # [item, S]
    D = post["delta"].stack(s=("chain", "draw")).values  # [variant, task, S]
    sel = np.random.default_rng(args.seed).choice(A.shape[1], size=min(500, A.shape[1]), replace=False)
    A, D = A[:, sel], D[:, :, sel]
    base_p = expit(A)  # [item, s]
    by_task, overall = [], []
    for j, v in enumerate(others):
        per_task = []
        for t, tn in enumerate(tasks):
            m = it_task == t
            change = (expit(A[m] + D[j, t][None, :]) - base_p[m]).mean(0)  # [s]
            per_task.append(change)
            by_task.append(_row(v, tn, change, args.rope))
        overall.append(_row(v, "average", np.mean(per_task, axis=0), args.rope))
    eff = pd.DataFrame(overall)
    nheads = df.groupby("variant")["n_heads"].first()
    eff["n_heads"] = eff["variant"].map(nheads)
    eff.to_csv(res / "effects.csv", index=False)
    pd.DataFrame(by_task).to_csv(res / "effects_by_task.csv", index=False)
    idata.to_netcdf(res / "idata.nc")
    summ = az.summary(idata, var_names=["mu_v", "tau", "sigma_a"])
    summ.to_csv(res / "diagnostics.csv")
    print(f"divergences: {int(idata.sample_stats['diverging'].sum())}; max R-hat: {summ['r_hat'].max():.3f}")
    print(eff.round(4).to_string(index=False))
    forest(eff, pd.DataFrame(by_task), args.rope, res / "figures" / "benchmarks.png")


def _row(v, task, change, rope):
    return {"variant": v, "task": task, "acc_change_mean": change.mean(),
            "acc_change_lo94": np.percentile(change, 3), "acc_change_hi94": np.percentile(change, 97),
            "p_in_rope": np.mean(np.abs(change) < rope), "p_below_rope": np.mean(change < -rope)}


def forest(eff, by_task, rope, path):
    e = eff.sort_values("acc_change_mean")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(e) + 1.4))
    y = np.arange(len(e))
    ax.axvspan(-rope, rope, color="#2ca02c", alpha=0.15, label=f"ROPE (±{rope:.0%})")
    ax.errorbar(e["acc_change_mean"], y,
                xerr=[e["acc_change_mean"] - e["acc_change_lo94"], e["acc_change_hi94"] - e["acc_change_mean"]],
                fmt="o", capsize=2, color="black")
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(y, [f"{v} ({n} heads)  P(in ROPE)={p:.2f}" for v, n, p in
                      zip(e["variant"], e["n_heads"], e["p_in_rope"])], fontsize=8)
    ax.set_xlabel("Accuracy change vs. unablated model\n(average of 5 benchmarks)")
    ax.set_title("Posterior accuracy change with 94% interval", fontsize=10)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
