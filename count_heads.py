import json

import pandas as pd

v = json.load(open("results_bench/variants.json"))
union = set()
for name, heads in v.items():
    union |= {tuple(h) for h in heads}
print("variants:", {k: len(h) for k, h in v.items()})
print("distinct heads touched across the 13 benchmark variants:", len(union))
o = json.load(open("results_pruning/orders.json"))
print("refusal heads (P>0.95):", len(o["refusal_heads"]))
raw = pd.concat(pd.read_parquet(p) for p in ["results/raw/layer_00.parquet"])
print("heads per layer in single-head run:", raw["head"].nunique())
fx = pd.read_csv("results/heads_refusal_harmful_horseshoe_per_head.csv").sort_values("post_mean")
fx = fx[fx["post_mean"].abs() < 5]
print("ranked refusal heads (excl. breaker), first 20:",
      [f"L{int(a)}.H{int(b)}" for a, b in zip(fx.layer[:20], fx.head[:20])])
print("n with P(effect<-0.1)>0.95:", int((fx.p_below_neg_delta > 0.95).sum()))
