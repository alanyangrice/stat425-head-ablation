"""Model loading, chat formatting, batched scoring, and per-head mean ablation.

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
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="cuda")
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


def _left_pad(pad_id: int, seqs: list[list[int]]) -> dict:
    """Left-pad token id lists. position_ids restart at 0 on the first real token, so padded and
    unpadded prompts see identical positions (a plain forward pass does not do this by itself)."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, L - len(s):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return {"input_ids": ids, "attention_mask": mask, "position_ids": pos}


def make_batches(tok, texts: list[str], batch_size: int, suffix_ids: list[int] | None = None):
    """Pre-tokenize once (optionally appending fixed suffix tokens); reused for every head."""
    seqs = [tok(t, add_special_tokens=False)["input_ids"] + list(suffix_ids or []) for t in texts]
    return [_left_pad(tok.pad_token_id, seqs[i:i + batch_size])
            for i in range(0, len(seqs), batch_size)]


def _forward(model, enc, ablator, n_keep):
    enc = {k: v.to(model.device) for k, v in enc.items()}
    if ablator is not None:
        ablator.mask = enc["attention_mask"]
    logits = model(**enc, logits_to_keep=n_keep).logits.float()
    return enc, torch.log_softmax(logits, dim=-1)


@torch.no_grad()
def last_logprobs(model, batches, ablator=None, keep_ids=None) -> torch.Tensor:
    """Next-token log-probabilities after each prompt (float32, CPU).
    Shape [n_prompts, len(keep_ids)] when keep_ids is given, else the full vocab."""
    out = []
    keep = None if keep_ids is None else torch.tensor(keep_ids, device=model.device)
    for enc in batches:
        _, lp = _forward(model, enc, ablator, 1)
        lp = lp[:, -1, :]
        out.append((lp if keep is None else lp[:, keep]).cpu())
    return torch.cat(out)


@torch.no_grad()
def suffix_logprob(model, batches, k: int, ablator=None) -> torch.Tensor:
    """Batches hold prompt + k suffix tokens. Returns log p(suffix | prompt), shape [n_prompts]."""
    out = []
    for enc in batches:
        enc, lp = _forward(model, enc, ablator, k + 1)
        tgt = enc["input_ids"][:, -k:]
        out.append(lp[:, :k, :].gather(-1, tgt[..., None]).squeeze(-1).sum(-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def greedy_generate(model, tok, texts: list[str], max_new_tokens: int = 24, batch_size: int = 32):
    """Greedy continuations. Returns (decoded texts, generated token id lists)."""
    outs, ids = [], []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        ids += new.tolist()
    return outs, ids


class HeadAblator:
    """Pre-forward hooks on every o_proj. Two modes:
    - collect=True: accumulate each head's mean output over all non-padding positions.
    - target=(layer, head) or set_heads([...]): replace those heads' outputs with their means
      at every position.
    """

    def __init__(self, model):
        cfg = model.config
        self.layers = model.model.layers
        self.n_layers = len(self.layers)
        self.n_heads = cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.n_heads
        self._targets = {}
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
            heads = self._targets.get(li)
            if not heads:
                return None
            x = x.clone()
            for h in heads:
                s = slice(h * self.head_dim, (h + 1) * self.head_dim)
                x[..., s] = self.means[li, s].to(x.dtype)
            return (x,) + tuple(args[1:])
        return hook

    @property
    def target(self):
        """Single ablated head (layer, head), or None. Setting it replaces any head set."""
        if len(self._targets) == 1:
            (li, hs), = self._targets.items()
            if len(hs) == 1:
                return (li, hs[0])
        return None

    @target.setter
    def target(self, t):
        self._targets = {} if t is None else {t[0]: [t[1]]}

    def set_heads(self, heads):
        """Ablate several heads at once: an iterable of (layer, head)."""
        targets = {}
        for li, h in heads:
            targets.setdefault(int(li), []).append(int(h))
        self._targets = targets

    @torch.no_grad()
    def compute_means(self, model, *batch_sets):
        """Mean head outputs over every non-padding position of all given batch sets."""
        self.collect = True
        for batches in batch_sets:
            last_logprobs(model, batches, ablator=self, keep_ids=[0])
        self.collect = False
        self.means = (self._sum / self._count).float()

    def remove(self):
        for h in self.handles:
            h.remove()
