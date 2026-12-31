"""Token selection: greedy, temperature, top-k and top-p (nucleus) sampling with per-request seeds.

Greedy decoding (temperature 0) is an argmax over fp32 logits and is deterministic. Sampled decoding uses one
CPU ``torch.Generator`` per request, so a fixed seed reproduces the same tokens for the same logits. Logits can
differ by floating point noise between batch compositions, so seeded sampling is reproducible for identical
runs, and usually (not always) across different batch compositions.
"""
from __future__ import annotations

import os
from typing import Optional

import torch


def make_generator(seed: Optional[int]) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) if seed is not None else int.from_bytes(os.urandom(8), "little") & ((1 << 63) - 1))
    return g


def filter_logits(logits: torch.Tensor, temperature: float, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Return fp32 log-space scores for one row of logits [V] after temperature, top-k and top-p filtering."""
    x = logits.float() / max(temperature, 1e-6)
    V = x.shape[-1]
    if 0 < top_k < V:
        kth = torch.topk(x, top_k).values[-1]
        x = x.masked_fill(x < kth, float("-inf"))
    if top_p < 1.0:
        sorted_x, order = torch.sort(x, descending=True)
        probs = torch.softmax(sorted_x, -1)
        cum = probs.cumsum(-1)
        # keep the smallest prefix whose mass reaches top_p (always keep the first token)
        drop = (cum - probs) >= top_p
        drop[0] = False
        x = x.scatter(0, order, sorted_x.masked_fill(drop, float("-inf")))
    return x


def sample_row(logits: torch.Tensor, temperature: float, top_k: int, top_p: float,
               generator: Optional[torch.Generator]) -> int:
    """Pick one token id from logits [V]."""
    if temperature == 0:
        return int(torch.argmax(logits.float()).item())
    x = filter_logits(logits.detach().to("cpu"), temperature, top_k, top_p)
    probs = torch.softmax(x, -1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def sample_batch(logits: torch.Tensor, params: list) -> list:
    """logits [B, V]; params: list of (temperature, top_k, top_p, generator) per row. Returns B token ids.

    Rows with temperature 0 are decided by one vectorized argmax; sampled rows are processed on the CPU.
    """
    B = logits.shape[0]
    greedy = torch.argmax(logits.float(), -1).tolist() if B else []
    out = []
    host = None
    for i, (temp, k, p, g) in enumerate(params):
        if temp == 0:
            out.append(int(greedy[i]))
        else:
            if host is None:
                host = logits.detach().float().to("cpu")
            out.append(sample_row(host[i], temp, k, p, g))
    return out
