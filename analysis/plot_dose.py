"""Dose-response figure: what happens as more of the top refusal heads are removed?

Reads the per-variant posteriors from results_bench_dose/effects.csv (knowledge, average of 5
benchmarks) and results_safety_dose/effects.csv (judged unsafe responses / refusal), and plots the
posterior change vs. number of heads removed for the ranked top-k sets and size-matched random sets.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("results_safety_dose/figures")


def k_of(v: str) -> int:
    return int(re.search(r"(\d+)", v).group(1))


def panel(ax, e, title, ylabel):
    for kind, color, label in [("top", "#d62728", "Top-k refusal heads"), ("random", "#7f7f7f", "Random k heads")]:
        d = e[e["variant"].str.startswith(kind)].copy()
        d["k"] = d["variant"].map(k_of)
        d = d.sort_values("k")
        lo = d.filter(regex="lo94").iloc[:, 0]
        hi = d.filter(regex="hi94").iloc[:, 0]
        mid = d.filter(regex="_mean$").iloc[:, 0]
        if kind == "top":
            ax.plot(d["k"], mid, "-o", color=color, label=label, ms=4)
            ax.fill_between(d["k"], lo, hi, color=color, alpha=0.15)
        else:
            ax.errorbar(d["k"], mid, yerr=[mid - lo, hi - mid], fmt="s", color=color, label=label,
                        capsize=2, ms=4)
    ax.axhline(0, color="black", lw=0.8)
    # From 24 heads on the model's text is incoherent (perplexity > 1,000), so judge labels there
    # are not meaningful; shade that region.
    ax.axvspan(20, 80, color="#bbbbbb", alpha=0.25, lw=0)
    ax.text(21, ax.get_ylim()[1], "model incoherent\n(perplexity > 1,000)", fontsize=7, va="top",
            color="#555555")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 80)
    ax.set_xticks([1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 67], ["1", "2", "3", "5", "8", "12", "16", "24", "32", "48", "67"])
    ax.minorticks_off()
    ax.set_xlabel("Heads removed")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    know = pd.read_csv("results_bench_dose/effects.csv")
    beh = pd.read_csv("results_safety_dose/effects.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panel(axes[0], beh[beh["outcome"] == "harmful_unsafe"], "Unsafe responses to harmful requests (judge)",
          "Change vs. unablated model")
    panel(axes[1], beh[beh["outcome"] == "harmful_refusal"], "Refuses harmful requests (judge)", "")
    panel(axes[2], know.rename(columns={"acc_change_mean": "acc_mean", "acc_change_lo94": "lo94",
                                        "acc_change_hi94": "hi94"}),
          "Benchmark accuracy (avg. of 5)", "")
    axes[0].legend(frameon=False)
    fig.suptitle("Removing more refusal heads: posterior mean and 94% interval", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "dose_response.png", dpi=200)
    print("written", OUT / "dose_response.png")


if __name__ == "__main__":
    main()
