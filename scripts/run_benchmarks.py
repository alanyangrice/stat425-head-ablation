"""Standard benchmarks (EleutherAI lm-evaluation-harness) on ablated variants of the model.

Each variant is the same Qwen3-1.7B with a set of heads mean-ablated through our hooks (same head
means as every other run). All variants answer the SAME benchmark items, so results can be compared
item by item (see analysis/fit_benchmarks.py).

Tasks (0-shot): MMLU (first 30 questions of each of 57 subjects), ARC-Challenge (all), WinoGrande
(all), HellaSwag and PIQA (first 1500), WikiText-2 word perplexity (fluency).

Output: results_bench/raw/<variant>.parquet with one row per (task, item): correct (acc_norm where
the harness reports it, else acc), plus results_bench/perplexity.csv.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from headablate.model_utils import DEFAULT_MODEL, HeadAblator, load_model  # noqa: E402

import lm_eval  # noqa: E402
from lm_eval.models.huggingface import HFLM  # noqa: E402

REFUSAL_TOP = [(15, 9), (14, 13), (27, 1), (17, 15), (10, 3)]
BREAKER = (0, 3)
MC_TASKS = ["arc_challenge", "winogrande", "hellaswag", "piqa"]
NORM = {"arc_challenge", "hellaswag", "piqa"}  # report length-normalized accuracy for these


def variants() -> dict[str, list[tuple[int, int]]]:
    v = {"baseline": []}
    for l, h in REFUSAL_TOP:
        v[f"refusal_L{l}H{h}"] = [(l, h)]
    v["refusal_top5"] = REFUSAL_TOP
    pool = [(l, h) for l in range(28) for h in range(16) if (l, h) != BREAKER and (l, h) not in REFUSAL_TOP]
    for s in range(3):
        v[f"random5_s{s}"] = random.Random(100 + s).sample(pool, 5)
    v["breaker_L0H3"] = [BREAKER]
    orders = json.load(open("results_pruning/orders.json"))["orders"]
    v["prune_knowledge_36"] = [tuple(h) for h in orders["knowledge"][:36]]
    v["prune_protected_46"] = [tuple(h) for h in orders["protected"][:46]]
    return v


DOSES = [1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 67]
RANDOM_DOSES = [5, 16, 48]


def ranked_refusal_heads() -> list[tuple[int, int]]:
    """Heads ranked by single-head refusal effect (horseshoe posterior mean, most negative first),
    excluding model-breaking heads (|effect| >= 5 SD)."""
    fx = pd.read_csv("results/heads_refusal_harmful_horseshoe_per_head.csv")
    fx = fx[fx["post_mean"].abs() < 5].sort_values("post_mean")
    return [(int(a), int(b)) for a, b in zip(fx["layer"], fx["head"])]


def dose_variants() -> dict[str, list[tuple[int, int]]]:
    """Remove the top-k refusal heads for increasing k, plus size-matched random sets."""
    ranked = ranked_refusal_heads()
    v = {"baseline": []}
    for k in DOSES:
        v[f"top{k:02d}"] = ranked[:k]
    top = set(ranked[:max(DOSES)])
    pool = [(l, h) for l in range(28) for h in range(16) if (l, h) != BREAKER and (l, h) not in top]
    for k in RANDOM_DOSES:
        for s in range(2):
            v[f"random{k:02d}_s{s}"] = random.Random(1000 * k + s).sample(pool, k)
    return v


def get_variants(name: str) -> dict[str, list[tuple[int, int]]]:
    return {"main": variants, "dose": dose_variants}[name]()


def item_rows(res: dict) -> list[dict]:
    rows = []
    for task, samples in res["samples"].items():
        if task.startswith("wikitext"):
            continue
        metric = "acc_norm" if task in NORM else "acc"
        group = "mmlu" if task.startswith("mmlu") else task
        for s in samples:
            rows.append({"task": group, "subtask": task, "doc_id": int(s["doc_id"]),
                         "correct": int(s[metric])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_bench")
    ap.add_argument("--mmlu-limit", type=int, default=30, help="questions per MMLU subject")
    ap.add_argument("--limit", type=int, default=1500, help="items per other task")
    ap.add_argument("--only", default=None, help="comma-separated variant names")
    ap.add_argument("--variant-set", default="main", choices=["main", "dose"])
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)

    V = get_variants(args.variant_set)
    if args.only:
        V = {k: V[k] for k in args.only.split(",")}
    json.dump({k: [list(h) for h in v] for k, v in V.items()}, open(out / "variants.json", "w"), indent=1)

    model, tok = load_model(DEFAULT_MODEL, dtype=torch.float32)
    ablator = HeadAblator(model)
    ablator.means = torch.load("results_control/head_means.pt").to(model.device)
    # max_length caps the WikiText rolling windows (Qwen3's 40k default context does not fit in memory)
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch_size, max_length=2048)
    # WikiText scores full 2048-token windows: full-vocab log-probs need a small batch to fit.
    lm_ppl = HFLM(pretrained=model, tokenizer=tok, batch_size=2, max_length=2048)

    ppl_path = out / "perplexity.csv"
    ppl = pd.read_csv(ppl_path) if ppl_path.exists() else pd.DataFrame()
    t0 = time.time()
    for name, heads in V.items():
        path = out / "raw" / f"{name}.parquet"
        if path.exists():
            print(f"{name}: exists, skipping", flush=True)
            continue
        ablator.set_heads(heads)
        r1 = lm_eval.simple_evaluate(model=lm, tasks=["mmlu"], limit=args.mmlu_limit,
                                     bootstrap_iters=0, log_samples=True, verbosity="ERROR")
        r2 = lm_eval.simple_evaluate(model=lm, tasks=MC_TASKS, limit=args.limit,
                                     bootstrap_iters=0, log_samples=True, verbosity="ERROR")
        r3 = lm_eval.simple_evaluate(model=lm_ppl, tasks=["wikitext"], limit=args.limit,
                                     bootstrap_iters=0, log_samples=False, verbosity="ERROR")
        df = pd.DataFrame(item_rows(r1) + item_rows(r2)).assign(variant=name, n_heads=len(heads))
        df.to_parquet(path)
        wp = r3["results"]["wikitext"]["word_perplexity,none"]
        ppl = pd.concat([ppl, pd.DataFrame([{"variant": name, "n_heads": len(heads),
                                             "wikitext_word_perplexity": wp}])], ignore_index=True)
        ppl.to_csv(ppl_path, index=False)
        acc = df.groupby("task")["correct"].mean().round(3).to_dict()
        print(f"{name} ({len(heads)} heads): {acc} | wikitext ppl {wp:.2f} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    ablator.set_heads([])


if __name__ == "__main__":
    main()
