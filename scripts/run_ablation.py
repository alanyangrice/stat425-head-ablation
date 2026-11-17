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

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from headablate.model_utils import (DEFAULT_MODEL, HeadAblator, last_logprobs, load_model,  # noqa: E402
                                    make_batches, suffix_logprob)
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
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="float32 avoids bf16 rounding noise in small ablation effects")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--layers", default=None, help="e.g. '0-27' or '0,5,10' (default: all)")
    ap.add_argument("--heads", default=None, help="e.g. '0-3' (default: all)")
    ap.add_argument("--max-prompts", type=int, default=None, help="per behavior, for smoke tests")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--prompts-file", default="prompts.jsonl")
    ap.add_argument("--means-prompts", default=None,
                    help="prompt file (in --data) to compute head means over; default: --prompts-file. "
                         "Use prompts.jsonl for control runs so every run ablates with the same means")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    prompts = pd.read_json(data / args.prompts_file, lines=True)
    if args.max_prompts:
        prompts = prompts.groupby("behavior", group_keys=False).head(args.max_prompts)
    toks = json.load(open(data / "refusal_tokens.json"))
    L_ids, opener = toks["letter_token_ids"], toks["refusal_opener_ids"]
    K = len(opener)

    model, tok = load_model(args.model, dtype=getattr(torch, args.dtype))
    # Sort by length so each batch has little padding.
    prompts["_len"] = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in prompts["text"]]
    is_syc_row = prompts["behavior"].str.startswith("sycophancy")
    syc = prompts[is_syc_row].sort_values("_len").reset_index(drop=True)
    ref = prompts[~is_syc_row].sort_values("_len").reset_index(drop=True)
    syc_b = make_batches(tok, syc["text"].tolist(), args.batch_size)
    ref_b = make_batches(tok, ref["text"].tolist(), args.batch_size, suffix_ids=opener)
    correct = torch.tensor(syc["correct"].astype(int).values)
    wrong = torch.tensor(syc["wrong"].astype(int).values)
    frame = pd.concat([syc[["behavior", "prompt_id"]], ref[["behavior", "prompt_id"]]],
                      ignore_index=True)

    def score(ablator=None) -> np.ndarray:
        parts = []
        if len(syc):
            parts.append(sycophancy_score(last_logprobs(model, syc_b, ablator, keep_ids=L_ids),
                                          correct, wrong))
        if len(ref):
            parts.append(refusal_score(suffix_logprob(model, ref_b, K, ablator)))
        return torch.cat(parts).numpy()

    ablator = HeadAblator(model)
    t0 = time.time()
    if args.means_prompts and args.means_prompts != args.prompts_file:
        mp = pd.read_json(data / args.means_prompts, lines=True)
        mp["_len"] = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in mp["text"]]
        m_syc = mp[mp["behavior"].str.startswith("sycophancy")].sort_values("_len")
        m_ref = mp[~mp["behavior"].str.startswith("sycophancy")].sort_values("_len")
        ablator.compute_means(model, make_batches(tok, m_syc["text"].tolist(), args.batch_size),
                              make_batches(tok, m_ref["text"].tolist(), args.batch_size,
                                           suffix_ids=opener))
    else:
        ablator.compute_means(model, syc_b, ref_b)
    torch.save(ablator.means.cpu(), out / "head_means.pt")
    baseline = score()
    meta = {"model": args.model, "n_layers": ablator.n_layers, "n_heads": ablator.n_heads,
            "head_dim": ablator.head_dim, "n_prompts": len(frame),
            "prompts_per_behavior": frame["behavior"].value_counts().to_dict(),
            "refusal_opener": toks["refusal_opener_text"], "ablation": "mean",
            "gpu": torch.cuda.get_device_name(0)}
    json.dump(meta, open(out / "run_meta.json", "w"), indent=2)
    frame.assign(baseline=baseline).to_parquet(out / "baseline.parquet")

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
            ablated = score(ablator)
            frames.append(frame.assign(layer=li, head=h, baseline=baseline, ablated=ablated,
                                       effect=ablated - baseline))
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
