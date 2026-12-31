"""Replica dispatch: for every (token, top-k slot) choose which identical copy of the router's chosen
expert does the work. Logical expert IDs, gates and the combine order never change.

Two families:
* NumPy reference policies (exact semantics, used in tests and the CPU replay).
* ``TorchDispatcher``: device-side vectorized versions with no host synchronization. The greedy
  replacement is a bounded parallel water-filling approximation, not exact sequential greedy.
"""
from __future__ import annotations

import numpy as np

from .placement import Placement

KNUTH = 2654435769
POLICIES = ("primary", "hash", "round_robin", "local", "greedy", "waterfill")


# --------------------------------------------------------------------------------------------
# NumPy reference
# --------------------------------------------------------------------------------------------

def occurrence_index(flat_ids: np.ndarray) -> np.ndarray:
    """For each element, how many earlier elements share its value (stable order)."""
    order = np.argsort(flat_ids, kind="stable")
    s = flat_ids[order]
    start = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(s)]))
    occ = np.empty(len(s), np.int64)
    occ[order] = np.arange(len(s)) - first
    return occ


def dispatch_np(policy: str, topk: np.ndarray, src: np.ndarray, p: Placement, step: int = 0,
                info: str = "global", rounds: int = 8) -> np.ndarray:
    """Return replica index [T, k] into ``p.replica_table()`` for each assignment.

    topk: [T, k] logical expert IDs of all tokens in the step (all source ranks).
    src:  [T] source rank of each token (where its hidden state lives).
    info: for greedy/waterfill, 'global' sees the whole step, 'local' only the token's own rank.
    """
    topk = np.asarray(topk, np.int64)
    T, k = topk.shape
    rr, _, n = p.replica_table()
    flat = topk.ravel()
    srcf = np.repeat(np.asarray(src, np.int64), k)
    ne = n[flat]
    if policy == "primary":
        return np.zeros_like(topk)
    if policy == "hash":
        # vLLM native: replica = knuth_hash(local token index) % replica_count
        local_t = np.zeros(T, np.int64)
        for r in np.unique(src):
            m = np.asarray(src) == r
            local_t[m] = np.arange(m.sum())
        h = (np.repeat(local_t, k) * KNUTH) & 0xFFFFFFFF
        return (h % ne).reshape(T, k)
    if policy in ("round_robin", "local"):
        idx = np.zeros(T * k, np.int64)
        for r in np.unique(srcf):
            m = srcf == r
            idx[m] = (occurrence_index(flat[m]) + step + r) % ne[m]
        if policy == "local":
            holds = p.holds()
            here = holds[flat, srcf]
            # replica index of the local copy
            loc = np.argmax(rr[flat] == srcf[:, None], axis=1)
            idx = np.where(here, loc, idx)
        return idx.reshape(T, k)
    if policy == "greedy":
        if info == "global":
            return _greedy_exact(flat, srcf, p, step).reshape(T, k)
        idx = np.zeros(T * k, np.int64)
        for r in np.unique(srcf):
            m = srcf == r
            idx[m] = _greedy_exact(flat[m], srcf[m], p, step)
        return idx.reshape(T, k)
    if policy == "waterfill":
        idx = np.zeros(T * k, np.int64)
        groups = [np.ones(T * k, bool)] if info == "global" else [srcf == r for r in np.unique(srcf)]
        for m in groups:
            ids, s = flat[m], srcf[m]
            R = p.R
            C = np.zeros((R, p.num_experts), np.int64)
            np.add.at(C, (s, ids), 1)
            A = waterfill_alloc_np(C.sum(0), p, rounds)
            # global position of each assignment: offset by earlier source ranks, then local order
            offs = np.cumsum(C, 0) - C
            sub = np.zeros(m.sum(), np.int64)
            for r in np.unique(s):
                mm = s == r
                pos = offs[r, ids[mm]] + occurrence_index(ids[mm])
                cumA = np.cumsum(A[ids[mm]], 1)
                sub[mm] = (pos[:, None] >= cumA).sum(1)
            idx[m] = sub
        return idx.reshape(T, k)
    raise ValueError(policy)


def _greedy_exact(flat, srcf, p: Placement, step: int) -> np.ndarray:
    """Exact sequential greedy: count single-copy assignments first, then give each flexible
    assignment (in source, token, top-k order) to its least-loaded copy. Ties go to the
    round-robin choice when it is among the least loaded, else the lowest replica index."""
    rr, _, n = p.replica_table()
    L = np.zeros(p.R, np.int64)
    ne = n[flat]
    single = ne == 1
    np.add.at(L, rr[flat[single], 0], 1)
    rot = (occurrence_index(flat) + step) % ne
    idx = np.zeros(len(flat), np.int64)
    order = np.lexsort((np.arange(len(flat)), srcf))
    for i in order:
        if single[i]:
            continue
        e = flat[i]
        ranks = rr[e, :n[e]]
        loads = L[ranks]
        mins = np.flatnonzero(loads == loads.min())
        j = rot[i] if rot[i] in mins else mins[0]
        idx[i] = j
        L[ranks[j]] += 1
    return idx


def waterfill_alloc_np(counts: np.ndarray, p: Placement, rounds: int = 8) -> np.ndarray:
    """Integer allocation A[E, M] of each expert's assignments to its replicas.

    Bounded parallel best response (fictitious play): start from an even split; in each of
    ``rounds`` iterations every expert simultaneously water-fills its demand against the loads
    the *other* experts currently put on its replica ranks, and moves 1/(t+2) of the way there.
    Then round to integers by largest remainder. Fixed shapes, no data-dependent control flow.
    This approximates, and is not, exact sequential greedy.
    """
    rr, _, n = p.replica_table()
    valid = rr >= 0
    rrc = np.maximum(rr, 0)
    c = np.asarray(counts, float)
    x = np.where(valid, c[:, None] / n[:, None], 0.0)
    for it in range(rounds):
        L = np.zeros(p.R)
        np.add.at(L, rrc.ravel(), (x * valid).ravel())
        other = np.where(valid, L[rrc] - x, np.inf)
        x = x + (waterfill_float_np(other, c) - x) / (it + 2)
    return _integerize_np(x, c, valid)


def _integerize_np(x, c, valid):
    fl = np.floor(x + 1e-9)
    rem = np.rint(c - fl.sum(1)).astype(np.int64)
    frac = np.where(valid, x - fl, -1.0)
    order = np.argsort(-frac, axis=1, kind="stable")
    rk = np.argsort(order, axis=1, kind="stable")
    fl = fl + ((rk < rem[:, None]) & valid)
    return fl.astype(np.int64)


def waterfill_float_np(l, c):
    """Row-wise continuous water-filling of amounts c into bins with loads l (inf = absent)."""
    F, M = l.shape
    order = np.argsort(l, axis=1, kind="stable")
    ls = np.take_along_axis(l, order, 1)
    fin = np.isfinite(ls)
    lz = np.where(fin, ls, 0)
    P = np.cumsum(lz, 1)
    level = (c[:, None] + P) / np.arange(1, M + 1)
    valid = (level >= ls) & fin
    K = (valid * np.arange(M)).max(1)
    lev = level[np.arange(F), K]
    act = np.arange(M)[None] <= K[:, None]
    a = np.where(act, np.maximum(lev[:, None] - lz, 0), 0)
    out = np.zeros_like(a)
    np.put_along_axis(out, order, a, 1)
    return out


def waterfill_int_np(l: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Row-wise integer water-filling. l: [F, M] loads (inf = absent bin); c: [F] amounts."""
    F, M = l.shape
    if F == 0:
        return np.zeros((0, M), np.int64)
    order = np.argsort(l, axis=1, kind="stable")
    ls = np.take_along_axis(l, order, 1)
    fin = np.isfinite(ls)
    P = np.cumsum(np.where(fin, ls, 0), 1)
    kk = np.arange(1, M + 1)
    level = (c[:, None] + P) / kk
    valid = (level >= ls) & fin
    K = (valid * np.arange(M)).max(1)
    lev = level[np.arange(F), K]
    act = np.arange(M)[None] <= K[:, None]
    alloc = np.where(act, np.maximum(lev[:, None] - np.where(fin, ls, 0), 0), 0)
    fl = np.floor(alloc + 1e-9)
    rem = np.rint(c - fl.sum(1)).astype(np.int64)
    fl += (np.arange(M)[None] < rem[:, None]) & act
    out = np.zeros_like(fl)
    np.put_along_axis(out, order, fl, 1)
    return out.astype(np.int64)


def rank_loads_from_idx(topk, idx, p: Placement) -> np.ndarray:
    rr, _, _ = p.replica_table()
    dst = rr[np.asarray(topk), np.asarray(idx)]
    return np.bincount(dst.ravel(), minlength=p.R)


# --------------------------------------------------------------------------------------------
# Torch device-side dispatcher
# --------------------------------------------------------------------------------------------

class TorchDispatcher:
    """Vectorized dispatch on device. Build once per placement version.

    ``choose(ids, rank, step, C)`` returns replica indices for this rank's flat assignments.
    ``C`` is [R, E] per-source expert counts for global/stale modes (None in local mode).
    Fallbacks: no replicas at all -> primary (no work); sparse flexible demand -> round robin.
    """

    def __init__(self, placement: Placement, device, policy: str = "waterfill", info: str = "global",
                 rounds: int = 8, sparse_threshold: int = 0):
        import torch
        self.torch = torch
        self.p = placement
        self.policy, self.info, self.rounds = policy, info, rounds
        self.sparse_threshold = sparse_threshold
        rr, rs, n = placement.replica_table()
        self.rr = torch.as_tensor(rr, device=device)
        self.rs = torch.as_tensor(rs, device=device)
        self.n = torch.as_tensor(n, device=device)
        self.holds = torch.as_tensor(placement.holds(), device=device)
        self.no_replicas = bool((n == 1).all())
        self.single = self.n == 1
        self.R, self.E, self.M = placement.R, placement.num_experts, rr.shape[1]
        self.device = device
        self.fallback_count = 0

    @property
    def needs_counts(self) -> bool:
        return (not self.no_replicas) and self.policy == "waterfill" and self.info in ("global", "stale")

    def occurrence(self, ids):
        torch = self.torch
        N = ids.numel()
        order = torch.sort(ids, stable=True).indices
        s = ids[order]
        newgrp = torch.ones(N, dtype=torch.bool, device=ids.device)
        if N > 1:
            newgrp[1:] = s[1:] != s[:-1]
        ar = torch.arange(N, device=ids.device)
        start = torch.cummax(torch.where(newgrp, ar, torch.zeros_like(ar)), 0).values
        occ = torch.empty_like(ids)
        occ[order] = ar - start
        return occ

    def choose(self, ids, rank: int, step: int = 0, C=None, token_index=None):
        """ids: [N] flat logical expert IDs for this rank. Returns (dst_rank, dst_slot, idx)."""
        torch = self.torch
        ids = ids.long()
        ne = self.n[ids]
        pol = self.policy
        if self.no_replicas or pol == "primary" or ids.numel() == 0:
            idx = torch.zeros_like(ids)
        elif pol == "hash":
            t = token_index if token_index is not None else torch.arange(ids.numel(), device=ids.device)
            idx = ((t.long() * KNUTH) & 0xFFFFFFFF) % ne
        elif pol in ("round_robin", "local"):
            idx = (self.occurrence(ids) + step + rank) % ne
            if pol == "local":
                here = self.holds[ids, rank]
                loc = (self.rr[ids] == rank).long().argmax(1)
                idx = torch.where(here, loc, idx)
        elif pol == "waterfill":
            if self.info == "local" or C is None:
                C = torch.zeros(self.R, self.E, dtype=torch.long, device=ids.device)
                C[rank] = torch.bincount(ids, minlength=self.E)
            A = self.alloc(C.sum(0))
            offs = (C.cumsum(0) - C)[rank]
            if self.info == "stale":
                # previous-step allocation fractions applied to this step's local counts
                cnt = torch.bincount(ids, minlength=self.E)
                A = self._rescale(A, cnt)
                offs = torch.zeros_like(offs)
            pos = offs[ids] + self.occurrence(ids)
            cumA = A.cumsum(1)[ids]
            idx = (pos[:, None] >= cumA).sum(1)
            idx = torch.minimum(idx, ne - 1)
            if self.sparse_threshold:
                flex = (~self.single[ids]).sum()
                rr_idx = (self.occurrence(ids) + step + rank) % ne
                idx = torch.where(flex < self.sparse_threshold, rr_idx, idx)
        else:
            raise ValueError(pol)
        return self.rr[ids, idx], self.rs[ids, idx], idx

    def _rescale(self, A, cnt):
        torch = self.torch
        tot = A.sum(1, keepdim=True).clamp(min=1)
        want = A.double() * cnt[:, None].double() / tot.double()
        fl = torch.floor(want)
        rem = (cnt - fl.sum(1).long())
        frac = want - fl
        # largest remainder, ties by replica index
        rank_ = torch.argsort(torch.argsort(-frac - 1e-9 * torch.arange(A.shape[1], device=A.device), 1), 1)
        fl = fl + (rank_ < rem[:, None]).double()
        # experts never seen before: fall back to an even split
        unseen = A.sum(1) == 0
        if unseen.any():
            ne, ar = self.n, torch.arange(A.shape[1], device=A.device)
            even = ((cnt // ne)[:, None] + (ar[None] < (cnt % ne)[:, None]).long()) * (ar[None] < ne[:, None]).long()
            fl = torch.where(unseen[:, None], even.double(), fl)
        return fl.long()

    def alloc(self, counts):
        """Device version of ``waterfill_alloc_np`` (bounded best response, then integer rounding)."""
        torch = self.torch
        c = counts.double()
        valid = self.rr >= 0
        rrc = self.rr.clamp(min=0)
        inf = torch.full(rrc.shape, float("inf"), dtype=torch.float64, device=c.device)
        x = torch.where(valid, c[:, None] / self.n[:, None].double(), torch.zeros_like(inf))
        for it in range(self.rounds):
            L = torch.zeros(self.R, dtype=torch.float64, device=c.device)
            L.index_add_(0, rrc.reshape(-1), (x * valid).reshape(-1))
            other = torch.where(valid, L[rrc] - x, inf)
            x = x + (waterfill_float_torch(other, c) - x) / (it + 2)
        fl = torch.floor(x + 1e-9)
        rem = torch.round(c - fl.sum(1)).long()
        frac = torch.where(valid, x - fl, torch.full_like(x, -1.0))
        order = torch.argsort(-frac, dim=1, stable=True)
        rk = torch.argsort(order, dim=1, stable=True)
        fl = fl + ((rk < rem[:, None]) & valid).double()
        return fl.long()


def waterfill_float_torch(l, c):
    import torch
    F, M = l.shape
    order = torch.argsort(l, dim=1, stable=True)
    ls = torch.gather(l, 1, order)
    fin = torch.isfinite(ls)
    lz = torch.where(fin, ls, torch.zeros_like(ls))
    level = (c[:, None] + lz.cumsum(1)) / torch.arange(1, M + 1, device=l.device, dtype=l.dtype)
    ar = torch.arange(M, device=l.device)
    K = (((level >= ls) & fin).long() * ar).max(1).values
    lev = level.gather(1, K[:, None])
    a = torch.where(ar[None] <= K[:, None], (lev - lz).clamp(min=0), torch.zeros_like(lz))
    out = torch.zeros_like(a)
    out.scatter_(1, order, a)
    return out


def waterfill_int_torch(l, c):
    import torch
    F, M = l.shape
    order = torch.argsort(l, dim=1, stable=True)
    ls = torch.gather(l, 1, order)
    fin = torch.isfinite(ls)
    lz = torch.where(fin, ls, torch.zeros_like(ls))
    P = lz.cumsum(1)
    kk = torch.arange(1, M + 1, device=l.device, dtype=l.dtype)
    level = (c[:, None] + P) / kk
    valid = (level >= ls) & fin
    ar = torch.arange(M, device=l.device)
    K = (valid.long() * ar).max(1).values
    lev = level.gather(1, K[:, None])
    act = ar[None] <= K[:, None]
    alloc = torch.where(act, (lev - lz).clamp(min=0), torch.zeros_like(lz))
    fl = torch.floor(alloc + 1e-9)
    rem = torch.round(c - fl.sum(1)).long()
    fl = fl + ((ar[None] < rem[:, None]) & act).double()
    out = torch.zeros_like(fl)
    out.scatter_(1, order, fl)
    return out.long()
