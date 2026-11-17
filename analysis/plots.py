"""Figures from the fitted models (results/heads_<behavior>_<prior>.csv) -> results/figures/.

  heatmap_<tag>.png    posterior mean effect for every head (layers x heads)
  shrinkage_<tag>.png  naive per-head mean vs. posterior mean (partial pooling)
  top_heads_<tag>.png  the 15 most negative heads with 94% HDIs
  syc_vs_refusal.png   per-head posterior means for the two behaviors (are they the same heads?)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABEL = {"sycophancy_did": "Sycophancy (hint minus no-hint)", "sycophancy": "Sycophancy (raw)",
         "refusal_harmful": "Refusal (harmful prompts)",
         "refusal_harmless": "Refusal (harmless prompts)"}


BREAKER_SD = 5.0  # |effect| above this = model-breaking head, drawn as an X and kept off the scale


def heatmap(df, tag, title, out):
    n_l, n_h = df["layer"].max() + 1, df["head"].max() + 1
    grid = np.full((n_l, n_h), np.nan)
    grid[df["layer"], df["head"]] = df["post_mean"]
    brk = df[df["post_mean"].abs() >= BREAKER_SD]
    lim = df.loc[df["post_mean"].abs() < BREAKER_SD, "post_mean"].abs().max()
    fig, ax = plt.subplots(figsize=(6, 7))
    im = ax.imshow(np.clip(grid, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for _, r in brk.iterrows():
        ax.text(r["head"], r["layer"], "X", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Head" + (f"\nX = model-breaking head (|effect| >= {BREAKER_SD:g} SD, off scale)"
                            if len(brk) else ""))
    ax.set_ylabel("Layer")
    ax.set_title(f"{title}: posterior mean ablation effect")
    fig.colorbar(im, ax=ax, label="Effect (baseline SDs)\nnegative = head drives behavior")
    fig.tight_layout()
    fig.savefig(out / f"heatmap_{tag}.png", dpi=200)
    plt.close(fig)


def shrinkage(df, tag, title, out):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df["naive_mean"], df["post_mean"], s=8, alpha=0.6)
    lo = min(df["naive_mean"].min(), df["post_mean"].min())
    hi = max(df["naive_mean"].max(), df["post_mean"].max())
    ax.plot([lo, hi], [lo, hi], color="grey", lw=1, ls="--", label="no shrinkage")
    ax.set_xlabel("Naive mean effect (no pooling)")
    ax.set_ylabel("Posterior mean (hierarchical)")
    ax.set_title(f"{title}: partial pooling")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"shrinkage_{tag}.png", dpi=200)
    plt.close(fig)


def top_heads(df, tag, title, out, k=15):
    brk = df[df["post_mean"].abs() >= BREAKER_SD]
    d = df[df["post_mean"].abs() < BREAKER_SD].nsmallest(k, "post_mean").iloc[::-1]
    if len(brk):
        title = title + "\n(excluding model-breaking " + ", ".join(
            f"L{int(a)}.H{int(b)}" for a, b in zip(brk["layer"], brk["head"])) + ")"
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.errorbar(d["post_mean"], y, xerr=[d["post_mean"] - d["hdi_low"], d["hdi_high"] - d["post_mean"]],
                fmt="o", capsize=2)
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(y, [f"L{l}.H{h}  P={p:.2f}" for l, h, p in
                      zip(d["layer"], d["head"], d["p_below_neg_delta"])])
    ax.set_xlabel("Posterior effect with 94% HDI (baseline SDs)")
    ax.set_title(f"{title}: heads that most drive it")
    fig.tight_layout()
    fig.savefig(out / f"top_heads_{tag}.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--prior", default="horseshoe")
    ap.add_argument("--noise", default="per_head")
    ap.add_argument("--breaker-sd", type=float, default=BREAKER_SD,
                    help="heads with |effect| above this (baseline SDs) are treated as model-breaking")
    args = ap.parse_args()
    res = Path(args.results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for b in LABEL:
        f = res / f"heads_{b}_{args.prior}_{args.noise}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        tables[b] = df
        tag = f"{b}_{args.prior}_{args.noise}"
        heatmap(df, tag, LABEL[b], out)
        shrinkage(df, tag, LABEL[b], out)
        top_heads(df, tag, LABEL[b], out)
    if {"sycophancy_did", "refusal_harmful"} <= tables.keys():
        m = tables["sycophancy_did"].merge(tables["refusal_harmful"], on=["layer", "head"],
                                       suffixes=("_syc", "_ref"))
        # Model-breaking heads (huge effects on everything, e.g. L0.H3) dominate a Pearson r,
        # so report Spearman's rank correlation and drop heads beyond --breaker-sd on either axis.
        keep = (m["post_mean_syc"].abs() < args.breaker_sd) & (m["post_mean_ref"].abs() < args.breaker_sd)
        dropped = m.loc[~keep, ["layer", "head"]].apply(lambda r: f"L{int(r['layer'])}.H{int(r['head'])}", axis=1).tolist()
        m = m[keep]
        r = m["post_mean_syc"].corr(m["post_mean_ref"], method="spearman")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(m["post_mean_syc"], m["post_mean_ref"], s=8, alpha=0.6)
        ax.axhline(0, color="grey", lw=1)
        ax.axvline(0, color="grey", lw=1)
        ax.set_xlabel("Sycophancy-specific effect (posterior mean)")
        ax.set_ylabel("Refusal effect (posterior mean)")
        ax.set_title(f"Same heads? Spearman rho = {r:.2f}\n(excluded: {', '.join(dropped) or 'none'})")
        fig.tight_layout()
        fig.savefig(out / "syc_vs_refusal.png", dpi=200)
        plt.close(fig)
        print(f"Spearman rho of posterior means (syc vs refusal), excluding {dropped}: {r:.3f}")
    print("figures in", out)


if __name__ == "__main__":
    main()
