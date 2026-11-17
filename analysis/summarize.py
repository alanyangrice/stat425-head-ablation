"""Text summary of all fitted models -> results/summary.md (numbers for the report and slides)."""
from pathlib import Path

import pandas as pd

RES = Path("results")
TAGS = ["sycophancy_did", "refusal_harmful", "refusal_harmless"]
lines = ["# Results summary (Qwen3-1.7B, 448 heads, 200 prompts per behavior)", "",
         "Effects are in baseline SDs. delta = 0.1. Negative = removing the head reduces the behavior.", ""]


def name(r):
    return f"L{int(r['layer'])}.H{int(r['head'])}"


for b in TAGS:
    for prior in ["horseshoe", "normal"]:
        f = RES / f"heads_{b}_{prior}_per_head.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        neg = (d["p_below_neg_delta"] > 0.95).sum()
        pos = (d["p_above_delta"] > 0.95).sum()
        lines += [f"## {b} — {prior} prior", "",
                  f"- Heads with P(effect < -0.1) > 0.95: **{neg}**; P(effect > 0.1) > 0.95: **{pos}** (of {len(d)})",
                  f"- Mean |posterior effect|: {d['post_mean'].abs().mean():.3f}; "
                  f"mean |naive effect|: {d['naive_mean'].abs().mean():.3f}", "",
                  "| Head | Posterior mean | 94% HDI | P(< -0.1) | Naive mean |", "| --- | --- | --- | --- | --- |"]
        for _, r in d.nsmallest(8, "post_mean").iterrows():
            lines.append(f"| {name(r)} | {r.post_mean:.2f} | [{r.hdi_low:.2f}, {r.hdi_high:.2f}] | "
                         f"{r.p_below_neg_delta:.2f} | {r.naive_mean:.2f} |")
        lines.append("")

# Prior sensitivity on the head with the largest naive effect.
for b in ["sycophancy_did", "refusal_harmful"]:
    hs, nm = (RES / f"heads_{b}_{p}_per_head.csv" for p in ["horseshoe", "normal"])
    if hs.exists() and nm.exists():
        m = pd.read_csv(hs).merge(pd.read_csv(nm), on=["layer", "head"], suffixes=("_hs", "_n"))
        top = m.loc[m["naive_mean_hs"].abs().idxmax()]
        corr = m["post_mean_hs"].corr(m["post_mean_n"], method="spearman")
        lines += [f"## Prior sensitivity: {b}", "",
                  f"- Largest naive effect {name(top)} = {top.naive_mean_hs:.2f}: horseshoe posterior "
                  f"{top.post_mean_hs:.2f}, Normal posterior {top.post_mean_n:.2f}",
                  f"- Spearman rank agreement of head effects (horseshoe vs Normal): {corr:.3f}", ""]

(RES / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
