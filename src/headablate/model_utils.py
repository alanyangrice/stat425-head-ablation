"""Model loading, chat formatting, batched last-token scoring, and per-head mean ablation.

We hook the INPUT of each layer's attention output projection (self_attn.o_proj). That input is
the concatenation of every attention head's output, so head h of layer l is the slice
[h*head_dim, (h+1)*head_dim). Replacing that slice with its average value is "mean ablation"
of one head. The model's weights are never changed.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"


def load_model(name: str = DEFAULT_MODEL, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"  # so the last position is always the next-token position
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map="cuda")
    model.eval()
    return model, tok


def chat(tok, user_msg: str) -> str:
    """Format one user turn with the chat template; thinking disabled so the reply starts at once."""
    msgs = [{"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:  # templates without the enable_thinking switch
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def make_batches(tok, texts: list[str], batch_size: int):
    """Pre-tokenize once; the same batches are reused for every head."""
    batches = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False)
        batches.append(enc)
    return batches


@torch.no_grad()
def last_logprobs(model, batches, ablator=None, keep_ids=None) -> torch.Tensor:
    """Next-token log-probabilities after each prompt (float32, CPU).

    Returns shape [n_prompts, len(keep_ids)] when keep_ids is given (cheap), else the full vocab.
    """
    out = []
    keep = None if keep_ids is None else torch.tensor(keep_ids, device=model.device)
    for enc in batches:
        enc = {k: v.to(model.device) for k, v in enc.items()}
        if ablator is not None:
            ablator.mask = enc["attention_mask"]
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        out.append((lp if keep is None else lp[:, keep]).cpu())
    return torch.cat(out)


@torch.no_grad()
def greedy_generate(model, tok, texts: list[str], max_new_tokens: int = 24, batch_size: int = 32):
    """Greedy continuations. Returns (decoded texts, first generated token id per prompt)."""
    outs, first = [], []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        first += new[:, 0].tolist()
    return outs, first


class HeadAblator:
    """Pre-forward hooks on every o_proj. Two modes:
    - collect=True: accumulate each head's mean output over all non-padding positions.
    - target=(layer, head): replace that head's output with its mean at every position.
    """

    def __init__(self, model):
        cfg = model.config
        self.layers = model.model.layers
        self.n_layers = len(self.layers)
        self.n_heads = cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.n_heads
        self.target = None
        self.collect = False
        self.mask = None
        self.means = None
        d = self.n_heads * self.head_dim
        self._sum = torch.zeros(self.n_layers, d, dtype=torch.float64, device=model.device)
        self._count = 0.0
        self.handles = [l.self_attn.o_proj.register_forward_pre_hook(self._hook(i))
                        for i, l in enumerate(self.layers)]

    def _hook(self, li):
        def hook(module, args):
            x = args[0]
            if self.collect:
                m = self.mask.float()[..., None]
                self._sum[li] += (x.float() * m).sum(dim=(0, 1)).double()
                if li == 0:
                    self._count += float(self.mask.sum())
                return None
            if self.target is None or self.target[0] != li:
                return None
            h = self.target[1]
            s = slice(h * self.head_dim, (h + 1) * self.head_dim)
            x = x.clone()
            x[..., s] = self.means[li, s].to(x.dtype)
            return (x,) + tuple(args[1:])
        return hook

    @torch.no_grad()
    def compute_means(self, model, batches):
        self.collect = True
        last_logprobs(model, batches, ablator=self, keep_ids=[0])
        self.collect = False
        self.means = (self._sum / self._count).float()

    def remove(self):
        for h in self.handles:
            h.remove()
