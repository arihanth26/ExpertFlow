"""Pure CPU reference for expert-parallel gather, expert compute and weighted combine.

Semantics contract (the same in the distributed layer):
* router: softmax over all experts in fp32, top-k, renormalize when norm_topk_prob, cast to dtype;
* expert(x) = down( silu(gate(x)) * up(x) ), with gate_up stored as one [2I, H] tensor (gate first);
* combine: out[t] = sum over k in router order of w[t,k] * expert_{e[t,k]}(x[t]), accumulated in fp32.
Replica choice may change *where* an expert runs, never which expert or which weight.
"""
from __future__ import annotations

import numpy as np

from .placement import Placement


def silu(x):
    return x / (1.0 + np.exp(-x))


def expert_np(x, w13, w2):
    I = w13.shape[0] // 2
    gu = x @ w13.T
    return (silu(gu[:, :I]) * gu[:, I:]) @ w2.T


def router_np(h, wg, k, norm=True):
    logits = h @ wg.T
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    # stable descending top-k (ties to lower expert id, like torch.topk on CPU in practice)
    idx = np.argsort(-p, axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(p, idx, 1)
    if norm:
        w = w / w.sum(1, keepdims=True)
    return idx, w


def dense_moe(h, topk, topw, W13, W2):
    """Unsharded reference: every expert computed where the token lives."""
    T, k = topk.shape
    out = np.zeros_like(h, dtype=np.float64)
    for t in range(T):
        for j in range(k):
            e = topk[t, j]
            out[t] += topw[t, j] * expert_np(h[t:t + 1], W13[e], W2[e])[0]
    return out


def materialize(p: Placement, W13, W2):
    """Slot weights per rank: copies of logical expert weights (zeros for empty slots)."""
    R, S = p.slots.shape
    s13 = np.zeros((R, S) + W13.shape[1:], W13.dtype)
    s2 = np.zeros((R, S) + W2.shape[1:], W2.dtype)
    for r in range(R):
        for j in range(S):
            e = p.slots[r, j]
            if e >= 0:
                s13[r, j], s2[r, j] = W13[e], W2[e]
    return s13, s2


def ep_moe(h, topk, topw, src, p: Placement, idx, s13, s2, slot_expert=None):
    """Simulated expert parallelism. Returns (out, stats).

    idx: replica index per assignment (from a dispatcher). Each rank gathers the assignments sent
    to it, groups them by slot, runs the slot's weights and returns results to their origin.
    ``slot_expert`` lets tests inject a stale or corrupted map; it must equal p.slots to be valid.
    """
    T, k = topk.shape
    rr, rs, n = p.replica_table()
    if (idx < 0).any() or (idx >= n[topk]).any():
        raise ValueError("replica index outside the expert's replica set")
    dst = rr[topk, idx]
    slot = rs[topk, idx]
    slot_expert = p.slots if slot_expert is None else slot_expert
    if (slot_expert[dst, slot] != topk).any():
        raise ValueError("assignment routed to a slot holding a different expert")
    flat_t = np.repeat(np.arange(T), k)
    flat_dst, flat_slot = dst.ravel(), slot.ravel()
    y = np.full((T * k,) + h.shape[1:], np.nan)
    seen = np.zeros(T * k, np.int64)
    per_rank = np.zeros(p.R, np.int64)
    for r in range(p.R):
        m = np.flatnonzero(flat_dst == r)
        per_rank[r] = len(m)
        for j in np.unique(flat_slot[m]):
            mm = m[flat_slot[m] == j]
            y[mm] = expert_np(h[flat_t[mm]], s13[r, j], s2[r, j])
            seen[mm] += 1
    if not (seen == 1).all():
        raise AssertionError("assignment conservation violated")
    y = y.reshape((T, k) + h.shape[1:])
    out = np.einsum("tk,tkh->th", topw, y)
    cross = int((dst != np.asarray(src)[:, None]).sum())
    return out, dict(per_rank=per_rank, cross_rank=cross, total=T * k)
