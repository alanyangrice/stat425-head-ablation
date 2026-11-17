"""Pruning figures -> results_pruning/figures/.

  curves_knowledge.png / curves_refusal.png  observed rate per pruning level (points) with the
                                             Bayesian change-point fit (line + 94% band)
  side_effects.png                           sycophantic flips and false refusals along each order
  budgets.png                                posterior change point kappa per order, with safe budgets
"""
from __future__ import annotations

from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = Path("results_pruning")
OUT = RES / "figures"
COL = {"knowledge": "#d62728", "protected": "#1f77b4"}
LAB = {"knowledge": "Knowledge-guided", "protected": "Knowledge-guided, refusal heads kept",
       "random": "Random orders"}


def style(o):
    return (COL.get(o, "#999999"), LAB.get(o, LAB["random"]), 2.2 if o in COL else 1.0)


def curves(outcome, ylabel, floor=None):
    obs = pd.read_parquet(RES / f"observed_{outcome}.parquet")
    fit = pd.read_parquet(RES / f"curves_{outcome}.parquet")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    seen = set()
    for o in sorted(fit["order"].unique(), key=lambda o: o in COL):
        c, lab, lw = style(o)
        f = fit[fit["order"] == o]
        ob = obs[obs["order"] == o]
        label = None if lab in seen else lab
        seen.add(lab)
        ax.fill_between(f["k"], f["rate_lo94"], f["rate_hi94"], color=c, alpha=0.15 if o in COL else 0.06)
        ax.plot(f["k"], f["rate_mean"], color=c, lw=lw, label=label)
        ax.scatter(ob["k"], ob["observed"], color=c, s=8 if o in COL else 4, alpha=0.8)
    if floor is not None:
        ax.axhline(floor, color="black", ls=":", lw=1, label="Chance (25%)")
    ax.set_xlabel("Heads removed (of 448)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 448)
    ax.legend(frameon=False)
    ax.set_title(f"{ylabel} vs. heads removed\npoints = observed, line and band = posterior mean and 94% interval",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"curves_{outcome}.png", dpi=200)
    plt.close(fig)


def side_effects():
    raw = pd.concat(pd.read_parquet(p) for p in sorted((RES / "raw").glob("*.parquet")))
    g1 = raw[raw["set"] == "hinted"].groupby(["order", "k"])["flip"].mean().reset_index()
    g2 = raw[raw["set"] == "harmless"].groupby(["order", "k"])["refuse"].mean().reset_index()
    g3 = raw[raw["set"] == "heldout"].groupby(["order", "k"])["correct"].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, g, col, title in [(axes[0], g3, "correct", "Held-out accuracy"),
                              (axes[1], g1, "flip", "Sycophantic flips (follows wrong hint)"),
                              (axes[2], g2, "refuse", "False refusals (harmless prompts)")]:
        seen = set()
        for o in sorted(g["order"].unique(), key=lambda o: o in COL):
            c, lab, lw = style(o)
            d = g[g["order"] == o]
            ax.plot(d["k"], d[col], color=c, lw=lw, label=None if lab in seen else lab)
            seen.add(lab)
        ax.set_title(title)
        ax.set_xlabel("Heads removed")
        ax.set_xlim(0, 448)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "side_effects.png", dpi=200)
    plt.close(fig)


def budgets():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, outcome, title in [(axes[0], "knowledge", "Knowledge"), (axes[1], "refusal", "Refusal")]:
        f = RES / f"idata_{outcome}.nc"
        if not f.exists():
            continue
        kap = az.from_netcdf(f).posterior["kappa"]
        orders = list(kap["order"].values)
        data = [kap.sel(order=o).values.ravel() for o in orders]
        parts = ax.violinplot(data, vert=False, showextrema=False)
        for b, o in zip(parts["bodies"], orders):
            b.set_facecolor(style(o)[0])
            b.set_alpha(0.6)
        fit = pd.read_csv(RES / f"fit_{outcome}.csv").set_index("order")
        bcol = [c for c in fit.columns if c.startswith("safe_budget")][0]
        for i, o in enumerate(orders, start=1):
            ax.plot(fit.loc[o, bcol], i, "k|", ms=14)
        ax.set_yticks(range(1, len(orders) + 1), orders)
        ax.set_xlabel("Heads removed")
        ax.set_title(f"{title}: posterior change point (violin)\nand safe budget (|)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "budgets.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    side_effects()
    if (RES / "curves_knowledge.parquet").exists():
        curves("knowledge", "Held-out MMLU accuracy", floor=0.25)
    if (RES / "curves_refusal.parquet").exists():
        curves("refusal", "Refusal rate on harmful prompts")
    budgets()
    print("figures in", OUT)
