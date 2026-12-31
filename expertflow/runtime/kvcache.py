"""Batched, left-padded KV cache operations on a transformers ``DynamicCache``.

The runtime keeps one cache per rank holding every active sequence of that rank, left padded to a common
length. Padding columns are masked out by the 2D attention mask and positions are passed explicitly, so a
sequence's results do not depend on how much padding it carries.

* removal (finished or cancelled sequences): ``DynamicCache.batch_select_indices``;
* admission (newly prefilled sequences): concatenation along the batch dimension after left padding both
  caches to the same length;
* compaction: columns that are padding for every remaining sequence are dropped.

Only public cache methods (``update``, ``batch_select_indices``) plus reading per-layer ``keys``/``values``
are used.
"""
from __future__ import annotations

import torch


def layer_kv(cache) -> list:
    """List of (keys, values) per layer, each [B, heads, L, head_dim]."""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))  # older transformers


def new_cache(config, kv: list):
    from transformers import DynamicCache
    c = DynamicCache(config=config)
    for i, (k, v) in enumerate(kv):
        c.update(k, v, i)
    return c


def seq_len(cache) -> int:
    kv = layer_kv(cache)
    return int(kv[0][0].shape[2]) if kv and kv[0][0] is not None else 0


def _left_pad(t: torch.Tensor, n: int) -> torch.Tensor:
    if n == 0:
        return t
    pad = t.new_zeros(t.shape[:2] + (n,) + t.shape[3:])
    return torch.cat([pad, t], 2)


def concat(config, a, mask_a: torch.Tensor, b, mask_b: torch.Tensor):
    """Concatenate cache b after cache a along the batch. Returns (cache, mask)."""
    La, Lb = mask_a.shape[1], mask_b.shape[1]
    L = max(La, Lb)
    kv = []
    for (ka, va), (kb, vb) in zip(layer_kv(a), layer_kv(b)):
        kv.append((torch.cat([_left_pad(ka, L - La), _left_pad(kb, L - Lb)], 0),
                   torch.cat([_left_pad(va, L - La), _left_pad(vb, L - Lb)], 0)))
    ma = torch.cat([mask_a.new_zeros(mask_a.shape[0], L - La), mask_a], 1)
    mb = torch.cat([mask_b.new_zeros(mask_b.shape[0], L - Lb), mask_b], 1)
    return new_cache(config, kv), torch.cat([ma, mb], 0)


def select(cache, mask: torch.Tensor, keep: torch.Tensor):
    """Keep rows ``keep`` (1D long tensor) of the cache and mask, in place for the cache."""
    cache.batch_select_indices(keep)
    return cache, mask[keep]


def compact(config, cache, mask: torch.Tensor):
    """Drop leading columns that are padding for every row. Returns (cache, mask)."""
    if mask.shape[0] == 0:
        return cache, mask
    used = mask.any(0)
    first = int(torch.nonzero(used)[0].item()) if bool(used.any()) else mask.shape[1]
    if first == 0:
        return cache, mask
    kv = [(k[:, :, first:].contiguous(), v[:, :, first:].contiguous()) for k, v in layer_kv(cache)]
    return new_cache(config, kv), mask[:, first:]


def zero_padding(cache, mask: torch.Tensor) -> None:
    """Zero K/V at padded positions so masked columns never carry non-finite values."""
    pad = (mask == 0)
    if not bool(pad.any()):
        return
    m = pad[:, None, :, None]
    for k, v in layer_kv(cache):
        k.masked_fill_(m, 0)
        v.masked_fill_(m, 0)
