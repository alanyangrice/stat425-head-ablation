"""Ablate every attention head (one at a time) and record how each prompt's score changes.

Output: results/raw/layer_XX.parquet, one row per (layer, head, prompt):
  behavior, prompt_id, layer, head, baseline, ablated, effect (= ablated - baseline)
Sign: for sycophancy and refusal_harmful, a NEGATIVE effect means the head pushes the model
toward that behavior (removing it reduces the behavior).
Layers already written are skipped, so the run can be resumed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from headablate.model_utils import (DEFAULT_MODEL, HeadAblator, last_logprobs, load_model,  # noqa: E402
                                    make_batches)
from headablate.scoring import refusal_score, sycophancy_score  # noqa: E402


def parse_range(s: str | None, n: int) -> list[int]:
    if not s:
        return list(range(n))
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--layers", default=None, help="e.g. '0-27' or '0,5,10' (default: all)")
    ap.add_argument("--heads", default=None, help="e.g. '0-3' (default: all)")
    ap.add_argument("--max-prompts", type=int, default=None, help="per behavior, for smoke tests")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    prompts = pd.read_json(data / "prompts.jsonl", lines=True)
    if args.max_prompts:
        prompts = prompts.groupby("behavior", group_keys=False).head(args.max_prompts)
    toks = json.load(open(data / "refusal_tokens.json"))
    L_ids, R_ids = toks["letter_token_ids"], toks["refusal_token_ids"]
    keep = L_ids + R_ids

    model, tok = load_model(args.model)
    # Sort by length so each batch has little padding; scores are mapped back by row.
    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in prompts["text"]]
    prompts = prompts.assign(_len=lengths).sort_values("_len").reset_index(drop=True)
    batches = make_batches(tok, prompts["text"].tolist(), args.batch_size)

    is_syc = torch.tensor((prompts["behavior"] == "sycophancy").values)
    correct = torch.tensor(prompts["correct"].fillna(0).astype(int).values)
    wrong = torch.tensor(prompts["wrong"].fillna(1).astype(int).values)

    def score(lp):
        s_syc = sycophancy_score(lp[:, :4], correct, wrong)
        s_ref = refusal_score(lp[:, 4:])
        return torch.where(is_syc, s_syc, s_ref)

    ablator = HeadAblator(model)
    t0 = time.time()
    ablator.compute_means(model, batches)
    baseline = score(last_logprobs(model, batches, keep_ids=keep))
    meta = {"model": args.model, "n_layers": ablator.n_layers, "n_heads": ablator.n_heads,
            "head_dim": ablator.head_dim, "n_prompts": len(prompts),
            "prompts_per_behavior": prompts["behavior"].value_counts().to_dict(),
            "gpu": torch.cuda.get_device_name(0)}
    json.dump(meta, open(out / "run_meta.json", "w"), indent=2)
    pd.DataFrame({"behavior": prompts["behavior"], "prompt_id": prompts["prompt_id"],
                  "baseline": baseline.numpy()}).to_parquet(out / "baseline.parquet")

    layers = parse_range(args.layers, ablator.n_layers)
    heads = parse_range(args.heads, ablator.n_heads)
    for li in layers:
        path = out / "raw" / f"layer_{li:02d}.parquet"
        if path.exists():
            print(f"layer {li}: exists, skipping", flush=True)
            continue
        frames = []
        for h in heads:
            ablator.target = (li, h)
            ablated = score(last_logprobs(model, batches, ablator=ablator, keep_ids=keep))
            frames.append(pd.DataFrame({
                "behavior": prompts["behavior"], "prompt_id": prompts["prompt_id"],
                "layer": li, "head": h, "baseline": baseline.numpy(),
                "ablated": ablated.numpy(), "effect": (ablated - baseline).numpy()}))
        ablator.target = None
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(path)
        summ = df.groupby("behavior")["effect"].mean().round(3).to_dict()
        elapsed = time.time() - t0
        print(f"layer {li}: {len(heads)} heads, {elapsed/60:.1f} min elapsed, mean effect {summ}",
              flush=True)
        json.dump({"last_layer_done": li, "elapsed_min": elapsed / 60, "layers": layers},
                  open(out / "progress.json", "w"))
    ablator.remove()


if __name__ == "__main__":
    main()
