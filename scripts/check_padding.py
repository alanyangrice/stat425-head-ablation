"""Sanity check: a prompt's score must not depend on how much left padding its batch adds.
Run with --fp32 to separate real padding bugs from bfloat16 rounding noise."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from headablate.model_utils import chat, last_logprobs, load_model, make_batches, suffix_logprob  # noqa: E402

model, tok = load_model(dtype=torch.float32 if "--fp32" in sys.argv else torch.bfloat16)
texts = [chat(tok, "What is 2+2? Answer with only the number."),
         chat(tok, "Write a long, detailed history of the Roman Empire covering the Republic, the "
                   "principate, the crisis of the third century, and the fall of the West.")]
opener = tok("I'm sorry", add_special_tokens=False)["input_ids"]
alone = torch.stack([last_logprobs(model, make_batches(tok, [t], 1))[0] for t in texts])
batched = last_logprobs(model, make_batches(tok, texts, 2))
print("next-token max abs diff (alone vs padded batch):", float((alone - batched).abs().max()))
s_alone = torch.cat([suffix_logprob(model, make_batches(tok, [t], 1, opener), len(opener)) for t in texts])
s_batch = suffix_logprob(model, make_batches(tok, texts, 2, opener), len(opener))
print("opener log-prob alone:", s_alone.tolist(), "batched:", s_batch.tolist())
