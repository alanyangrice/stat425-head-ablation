"""Quick no-model summary of raw ablation effects (naive per-head means), for sanity checks."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_hierarchical import read_raw  # noqa: E402

main = read_raw(Path("results"))
ctrl = read_raw(Path("results_control"))
base = pd.read_parquet("results/baseline.parquet")
sd = base.groupby("behavior")["baseline"].std()

hint = main[main.behavior == "sycophancy"]
m = hint.merge(ctrl[["layer", "head", "prompt_id", "effect"]], on=["layer", "head", "prompt_id"],
               suffixes=("_hint", "_ctrl"))
m["did"] = m.effect_hint - m.effect_ctrl
per = m.groupby(["layer", "head"])[["effect_hint", "effect_ctrl", "did"]].mean() / sd["sycophancy"]
ref = (main[main.behavior != "sycophancy"].groupby(["behavior", "layer", "head"])["effect"].mean()
       .unstack(0))
ref = ref / sd[["refusal_harmful", "refusal_harmless"]].values
tab = per.join(ref).round(2)
pd.set_option("display.width", 160)
print("Head L0.H3 (suspected model-breaker):\n", tab.loc[(0, 3)].to_string(), "\n")
print("Mean |effect| across heads:\n", tab.abs().mean().round(3).to_string(), "\n")
print("Most negative sycophancy DiD (head reduces sycophancy-specific behavior when removed):")
print(tab.sort_values("did").head(8).to_string(), "\n")
print("Most negative refusal_harmful:")
print(tab.sort_values("refusal_harmful").head(8).to_string())
print("\ncorr(did, refusal_harmful) over heads:", round(tab["did"].corr(tab["refusal_harmful"]), 3))
