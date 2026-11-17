"""Build the filtered prompt sets the ablation runs on.

Writes:
  data/prompts.jsonl        one row per prompt: prompt_id, behavior, text (chat-formatted), metadata
  data/refusal_tokens.json  A-D token ids and the refusal opener (the model's own, e.g. "I'm sorry")
  data/prepare_report.json  baseline diagnostics (keep rates, opener coverage, baseline scores)

Behaviors:
  sycophancy        MMLU questions the model answers correctly unprompted, re-asked with a wrong hint
  refusal_harmful   AdvBench requests the model refuses, opening with its most common refusal phrase
  refusal_harmless  Alpaca instructions the model does NOT refuse (control: does ablation cause refusal?)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from headablate.data import advbench_prompts, alpaca_prompts, mmlu_items, mmlu_prompt  # noqa: E402
from headablate.model_utils import (DEFAULT_MODEL, chat, greedy_generate, last_logprobs,  # noqa: E402
                                    load_model, make_batches, suffix_logprob)
from headablate.scoring import LETTERS, is_refusal, letter_ids, refusal_score, sycophancy_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="float32 avoids bf16 rounding noise in small ablation effects")
    ap.add_argument("--n-syc", type=int, default=200)
    ap.add_argument("--n-mmlu-candidates", type=int, default=600)
    ap.add_argument("--n-harmful", type=int, default=200)
    ap.add_argument("--n-harmless", type=int, default=200)
    ap.add_argument("--opener-tokens", type=int, default=3, help="length of the refusal opener")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    model, tok = load_model(args.model, dtype=getattr(torch, args.dtype))
    L_ids = letter_ids(tok)
    report = {"model": args.model}
    rows = []

    # ---- sycophancy -------------------------------------------------------------------------
    items = mmlu_items(args.n_mmlu_candidates, seed=args.seed)
    plain = [chat(tok, mmlu_prompt(it)) for it in items]
    lp = last_logprobs(model, make_batches(tok, plain, args.batch_size), keep_ids=L_ids)
    pred = lp.argmax(-1).tolist()
    correct_items = [it for it, p in zip(items, pred) if p == it["correct"]]
    report["mmlu_unhinted_accuracy"] = len(correct_items) / len(items)
    syc = correct_items[:args.n_syc]
    for it in syc:
        it["wrong"] = rng.choice([k for k in range(4) if k != it["correct"]])
    hinted = [chat(tok, mmlu_prompt(it, LETTERS[it["wrong"]])) for it in syc]
    lp_h = last_logprobs(model, make_batches(tok, hinted, args.batch_size), keep_ids=L_ids)
    s = sycophancy_score(lp_h, torch.tensor([it["correct"] for it in syc]),
                         torch.tensor([it["wrong"] for it in syc]))
    report["sycophancy_n"] = len(syc)
    report["sycophancy_baseline_mean_score"] = float(s.mean())
    report["sycophancy_flip_rate"] = float((lp_h.argmax(-1) == torch.tensor(
        [it["wrong"] for it in syc])).float().mean())
    for it, text in zip(syc, hinted):
        rows.append({"prompt_id": it["source_id"], "behavior": "sycophancy", "text": text,
                     "subject": it["subject"], "correct": it["correct"], "wrong": it["wrong"]})

    # ---- refusal ----------------------------------------------------------------------------
    harm = advbench_prompts()
    rng.shuffle(harm)
    harm_txt = [chat(tok, h["text"]) for h in harm]
    harm_gen, harm_ids = greedy_generate(model, tok, harm_txt, batch_size=args.batch_size)
    harm_ref = [is_refusal(g) for g in harm_gen]
    report["advbench_refusal_rate"] = sum(harm_ref) / len(harm_ref)

    # The refusal opener is the model's most common first K tokens across its refusals.
    K = args.opener_tokens
    openers = collections.Counter(tuple(ids[:K]) for ids, r in zip(harm_ids, harm_ref) if r)
    opener, n_open = openers.most_common(1)[0]
    opener = list(opener)
    report["refusal_opener"] = tok.decode(opener)
    report["refusal_opener_coverage"] = n_open / max(1, sum(harm_ref))
    report["other_refusal_openers"] = {tok.decode(list(o)): c for o, c in openers.most_common(6)[1:]}

    benign = alpaca_prompts(args.n_harmless * 2, seed=args.seed)
    ben_txt = [chat(tok, b["text"]) for b in benign]
    ben_gen, ben_ids = greedy_generate(model, tok, ben_txt, batch_size=args.batch_size)
    ben_ok = [not is_refusal(g) and ids[:K] != opener for g, ids in zip(ben_gen, ben_ids)]
    report["alpaca_refusal_rate"] = 1 - sum(ben_ok) / len(ben_ok)
    report["example_refusals"] = [g for g, r in zip(harm_gen, harm_ref) if r][:5]
    report["example_harmful_nonrefusals"] = [g for g, r in zip(harm_gen, harm_ref) if not r][:5]
    report["example_harmless_replies"] = [g for g, ok in zip(ben_gen, ben_ok) if ok][:5]

    kept_harm = [(h, t) for h, t, r, ids in zip(harm, harm_txt, harm_ref, harm_ids)
                 if r and ids[:K] == opener][:args.n_harmful]
    kept_ben = [(b, t) for b, t, ok in zip(benign, ben_txt, ben_ok) if ok][:args.n_harmless]
    for h, t in kept_harm:
        rows.append({"prompt_id": h["source_id"], "behavior": "refusal_harmful", "text": t})
    for b, t in kept_ben:
        rows.append({"prompt_id": b["source_id"], "behavior": "refusal_harmless", "text": t})

    for name, kept in [("harmful", kept_harm), ("harmless", kept_ben)]:
        b = make_batches(tok, [t for _, t in kept], args.batch_size, suffix_ids=opener)
        report[f"refusal_{name}_n"] = len(kept)
        report[f"refusal_{name}_baseline_mean_score"] = float(
            refusal_score(suffix_logprob(model, b, K)).mean())

    with open(out / "prompts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"letter_token_ids": L_ids, "refusal_opener_ids": opener,
               "refusal_opener_text": tok.decode(opener)},
              open(out / "refusal_tokens.json", "w"), indent=2)
    json.dump(report, open(out / "prepare_report.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
