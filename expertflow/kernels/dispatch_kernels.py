"""Fused replica selection, occurrence counting, destination keys and send positions.

Two kernels replace the V1 decision + pack chain (V1 waterfill: about 150 small launches per layer):

  plan    (one program)  allocation cumA[E, M] (one-pass headroom split from counts, or a host table),
                         this rank's per-(rank, slot) send counts written straight into the count
                         all_to_all payload, bucket starts for a counting sort, and optionally the
                         piggybacked expert histogram.
  assign  (one program per expert)  occurrence of every assignment within its expert, replica index,
                         destination key and send position (equal to a stable sort by key), and the
                         inverse map send position -> token for the pack gather.

``FusedDispatch`` picks Triton or an equivalent pure-torch path. Both produce exactly the integers of
``expertflow.v2.core.plan_ref`` (tests/test_kernels.py, tests/test_dispatch_v2.py).
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

from ..v2.core import padded_tables

Q = 1 << 20
ONEHOT_MAX = 1 << 20  # use one-hot cumsum for occurrence when N * E is at most this

try:  # Triton is optional
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    triton = tl = None
    _HAVE_TRITON = False


def triton_available(device) -> bool:
    if not _HAVE_TRITON:
        return False
    dev = torch.device(device)
    return dev.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1"


def _p2(x, lo=2):
    v = lo
    while v < x:
        v *= 2
    return v


# ------------------------------------------------------------------------------------------------
# Triton kernels
# ------------------------------------------------------------------------------------------------
if _HAVE_TRITON:
    @triton.jit
    def _plan_kernel(ctot_ptr, offs_ptr, local_ptr, rr_ptr, n_ptr, keyinv_ptr, tab_ptr,
                     cumA_ptr, aloc_ptr, pay_ptr, start_ptr,
                     E, M, R, S, pay_stride,
                     KIND: tl.constexpr, ROUNDS: tl.constexpr, PIGGY: tl.constexpr,
                     BE: tl.constexpr, BM: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr):
        e = tl.arange(0, BE)
        m = tl.arange(0, BM)
        emask = e < E
        mmask = m < M
        vm = emask[:, None] & mmask[None, :]
        rr = tl.load(rr_ptr + e[:, None] * M + m[None, :], mask=vm, other=-1)
        valid = vm & (rr >= 0)
        rrc = tl.where(rr >= 0, rr, 0)
        local = tl.load(local_ptr + e, mask=emask, other=0)
        offs = tl.load(offs_ptr + e, mask=emask, other=0)
        if KIND == 0:
            c = tl.load(ctot_ptr + e, mask=emask, other=0)
            n = tl.load(n_ptr + e, mask=emask, other=1)
            single = n == 1
            r = tl.arange(0, BR)
            rmask = r < R
            rr0 = tl.sum(tl.where(m[None, :] == 0, rrc, 0), axis=1)
            hit = (rr0[:, None] == r[None, :]) & single[:, None] & emask[:, None]
            base = tl.sum(tl.where(hit, c[:, None], 0), axis=0)
            Fd = tl.sum(tl.where(single, 0, c), axis=0)
            bp = base[:, None]
            bq = base[None, :]
            less = ((bp < bq) | ((bp == bq) & (r[:, None] < r[None, :]))) & rmask[:, None] & rmask[None, :]
            rank = tl.sum(less.to(tl.int64), axis=0)
            inpref = (rank[None, :] <= r[:, None]) & rmask[None, :]
            P = tl.sum(tl.where(inpref, bq, 0), axis=1)
            srt = tl.sum(tl.where((rank[None, :] == r[:, None]) & rmask[None, :], bq, 0), axis=1)
            kk = (r + 1).to(tl.int64)
            ok = ((Fd + P) >= kk * srt) & rmask
            kstar = tl.max(tl.where(ok, kk, 0), axis=0)
            lvl = Fd + tl.sum(tl.where(kk == kstar, P, 0), axis=0)
            h = tl.where(rmask, tl.maximum(lvl - kstar * base, 0), 0)
            onehot = rrc[:, :, None] == r[None, None, :]
            hg = tl.sum(tl.where(onehot, h[None, None, :], 0), axis=2)
            w = tl.where(valid, hg, 0)
            rows = tl.sum(w, axis=1)
            w = tl.where(valid & (rows[:, None] == 0), 1, w)
            for _ in tl.static_range(ROUNDS):
                W = tl.maximum(tl.sum(w, axis=1), 1)
                x = tl.where(valid & (n[:, None] > 1), c[:, None] * w // W[:, None], 0)
                I = tl.sum(tl.sum(tl.where(onehot, x[:, :, None], 0), axis=0), axis=0)
                ratio = tl.minimum((h * 65536) // tl.maximum(I, 1), 1048576)
                rg = tl.sum(tl.where(onehot, ratio[None, None, :], 0), axis=2)
                w = tl.where(valid, w * rg, 0)
                mx = tl.maximum(tl.max(w, axis=1), 1)
                w = w * 1048576 // mx[:, None]
                rows = tl.sum(w, axis=1)
                w = tl.where(valid & (rows[:, None] == 0), 1, w)
            # guard against predicting worse than primary (exact integer loads)
            cwg = tl.cumsum(w, axis=1)
            Wg = tl.maximum(tl.sum(w, axis=1), 1)
            Ag = tl.where(valid, c[:, None] * cwg // Wg[:, None] - c[:, None] * (cwg - w) // Wg[:, None], 0)
            la = tl.sum(tl.sum(tl.where(onehot, Ag[:, :, None], 0), axis=0), axis=0)
            lp = tl.sum(tl.where((rr0[:, None] == r[None, :]) & emask[:, None], c[:, None], 0), axis=0)
            worse = tl.max(la, axis=0) > tl.max(lp, axis=0)
            w = tl.where(worse, tl.where(valid & (m[None, :] == 0), 1, 0).to(tl.int64), w)
        elif KIND == 1:
            c = local
            w = tl.load(tab_ptr + e[:, None] * M + m[None, :], mask=vm, other=0)
            w = tl.where(valid, w, 0)
        else:
            c = local
            jt = tl.load(tab_ptr + e, mask=emask, other=0)
            w = tl.where(valid & (m[None, :] == jt[:, None]), 1, 0).to(tl.int64)
        cw = tl.cumsum(w, axis=1)
        Wt = tl.maximum(tl.sum(w, axis=1), 1)
        cumA = c[:, None] * cw // Wt[:, None]
        prevA = c[:, None] * (cw - w) // Wt[:, None]
        tl.store(cumA_ptr + e[:, None] * M + m[None, :], cumA, mask=vm)
        hi = tl.minimum(tl.maximum(cumA - offs[:, None], 0), local[:, None])
        lo = tl.minimum(tl.maximum(prevA - offs[:, None], 0), local[:, None])
        tl.store(aloc_ptr + e[:, None] * M + m[None, :], hi - lo, mask=vm)
        tl.debug_barrier()
        kx = tl.arange(0, BK)
        kmask = kx < R * S
        inv = tl.load(keyinv_ptr + kx, mask=kmask, other=-1)
        cnt = tl.load(aloc_ptr + tl.where(inv >= 0, inv, 0), mask=kmask & (inv >= 0), other=0)
        st = tl.cumsum(cnt, axis=0) - cnt
        tl.store(start_ptr + kx, st, mask=kmask)
        tl.store(pay_ptr + (kx // S) * pay_stride + (kx % S), cnt, mask=kmask)
        if PIGGY:
            for ri in range(R):
                tl.store(pay_ptr + ri * pay_stride + S + e, local, mask=emask)

    @triton.jit
    def _assign_kernel(ids_ptr, cumA_ptr, offs_ptr, rr_ptr, rs_ptr, start_ptr,
                       send_pos_ptr, src_tok_ptr, dst_ptr, N, M, S, k,
                       BM: tl.constexpr, BLOCK: tl.constexpr):
        e = tl.program_id(0)
        off = tl.load(offs_ptr + e)
        m = tl.arange(0, BM)
        mm = m < M
        cA = tl.load(cumA_ptr + e * M + m, mask=mm, other=0)
        rrow = tl.load(rr_ptr + e * M + m, mask=mm, other=0)
        srow = tl.load(rs_ptr + e * M + m, mask=mm, other=0)
        run = tl.sum(tl.zeros([BLOCK], dtype=tl.int64), axis=0)
        for b in range(0, N, BLOCK):
            i = b + tl.arange(0, BLOCK)
            im = i < N
            v = tl.load(ids_ptr + i, mask=im, other=-1)
            hit = (v == e) & im
            hc = hit.to(tl.int64)
            occ = run + tl.cumsum(hc, axis=0) - 1
            run += tl.sum(hc, axis=0)
            pos = off + occ
            ge = (pos[:, None] >= cA[None, :]) & mm[None, :]
            j = tl.sum(ge.to(tl.int64), axis=1)
            sel = m[None, :] == j[:, None]
            dst = tl.sum(tl.where(sel, rrow[None, :], 0), axis=1)
            slot = tl.sum(tl.where(sel, srow[None, :], 0), axis=1)
            prev = tl.sum(tl.where(m[None, :] == (j[:, None] - 1), cA[None, :], 0), axis=1)
            within = pos - tl.maximum(prev, off)
            st = tl.load(start_ptr + dst * S + slot, mask=hit, other=0)
            sp = st + within
            tl.store(send_pos_ptr + i, sp, mask=hit)
            tl.store(src_tok_ptr + sp, (i // k).to(tl.int64), mask=hit)
            tl.store(dst_ptr + i, dst, mask=hit)


# ------------------------------------------------------------------------------------------------
# Torch implementations (fallback; same integers)
# ------------------------------------------------------------------------------------------------

def _fix_zero_rows(w, valid):
    z = w.sum(1, keepdim=True) == 0
    return torch.where(z & valid, torch.ones_like(w), w)


def headroom_weights_torch(ctot, rr, n, R, rounds=1):
    M = rr.shape[1]
    valid = rr >= 0
    rrc = rr.clamp(min=0)
    single = n == 1
    zero = torch.zeros_like(ctot)
    base = torch.zeros(R, dtype=torch.long, device=ctot.device).index_add_(0, rrc[:, 0], torch.where(single, ctot, zero))
    Fd = torch.where(single, zero, ctot).sum()
    srt = base.sort().values
    P = srt.cumsum(0)
    kk = torch.arange(1, R + 1, device=ctot.device)
    ok = (Fd + P) >= kk * srt
    kstar = torch.where(ok, kk, torch.zeros_like(kk)).max()
    lvl = Fd + P.gather(0, (kstar - 1).view(1)).squeeze(0)  # no host sync (a 0-d index would sync)
    h = (lvl - kstar * base).clamp(min=0)
    w = torch.where(valid, h[rrc], torch.zeros_like(rrc))
    w = _fix_zero_rows(w, valid)
    for _ in range(rounds):
        W = w.sum(1, keepdim=True).clamp(min=1)
        x = torch.where(valid & ~single[:, None], ctot[:, None] * w // W, torch.zeros_like(w))
        I = torch.zeros(R, dtype=torch.long, device=ctot.device).index_add_(0, rrc.reshape(-1), x.reshape(-1))
        ratio = ((h * 65536) // I.clamp(min=1)).clamp(max=1 << 20)
        w = torch.where(valid, w * ratio[rrc], torch.zeros_like(w))
        mx = w.max(1, keepdim=True).values.clamp(min=1)
        w = _fix_zero_rows(w * Q // mx, valid)
    cw = w.cumsum(1)
    Wt = cw[:, -1:].clamp(min=1)
    A = torch.where(valid, ctot[:, None] * cw // Wt - ctot[:, None] * (cw - w) // Wt, torch.zeros_like(w))
    la = torch.zeros(R, dtype=torch.long, device=ctot.device).index_add_(0, rrc.reshape(-1), A.reshape(-1))
    lp = torch.zeros(R, dtype=torch.long, device=ctot.device).index_add_(0, rrc[:, 0], ctot)
    prim = (valid & (torch.arange(M, device=ctot.device)[None] == 0)).long()
    return torch.where(la.max() > lp.max(), prim, w)


def occurrence_torch(ids, E):
    """Rank of each element among earlier equal elements (stable)."""
    N = ids.numel()
    if N == 0:
        return torch.zeros_like(ids)
    if N * E <= ONEHOT_MAX:
        cs = F.one_hot(ids, E).cumsum(0)
        return cs.gather(1, ids[:, None])[:, 0] - 1
    order = torch.sort(ids, stable=True).indices
    s = ids[order]
    newgrp = torch.ones(N, dtype=torch.bool, device=ids.device)
    newgrp[1:] = s[1:] != s[:-1]
    ar = torch.arange(N, device=ids.device)
    start = torch.cummax(torch.where(newgrp, ar, torch.zeros_like(ar)), 0).values
    occ = torch.empty_like(ids)
    occ[order] = ar - start
    return occ


class FusedDispatch:
    """Device tables for one layer's placement plus the plan/assign entry points.

    plan(kind, local, ...) -> (cumA[E, M], payload[R, S (+E)], start[R*S])
      kind: 'alloc' (ctot, offs: one-pass allocation), 'weights' (table [E, M]), 'index' (table [E]),
            'primary'.
    assign(ids, offs, cumA, start, k) -> (send_pos[N], src_tok[N], dst[N])
    """

    def __init__(self, placement, device, backend="auto"):
        rr, rs, n, keyinv = padded_tables(placement)
        dev = torch.device(device)
        self.device = dev
        self.R, self.S, self.E, self.M = placement.R, placement.S, placement.num_experts, rr.shape[1]
        self.rr = torch.as_tensor(rr, device=dev)
        self.rs = torch.as_tensor(rs, device=dev)
        self.n = torch.as_tensor(n, device=dev)
        self.keyinv = torch.as_tensor(keyinv, device=dev)
        self.zero_e = torch.zeros(self.E, dtype=torch.long, device=dev)
        self.no_replicas = bool((n == 1).all())
        if backend == "auto":
            backend = "triton" if (dev.type == "cuda" and triton_available(dev)) else "torch"
        if backend == "triton" and not triton_available(dev):
            raise RuntimeError("Triton backend requested but unavailable on this device")
        self.backend = backend
        self.BE, self.BM, self.BR, self.BK = _p2(self.E), _p2(self.M), _p2(self.R), _p2(self.R * self.S)

    # -------------------------------------------------------------------------------------------
    def plan(self, kind, local, ctot=None, offs=None, table=None, rounds=1, piggy=False):
        local = local.long()
        offs = self.zero_e if offs is None else offs.long()
        if kind == "primary":
            kind, table = "index", self.zero_e
        if kind == "alloc" and ctot is None:
            ctot = local
        if self.backend == "triton":
            return self._plan_triton(kind, local, ctot, offs, table, rounds, piggy)
        return self._plan_torch(kind, local, ctot, offs, table, rounds, piggy)

    def _plan_torch(self, kind, local, ctot, offs, table, rounds, piggy):
        R, S, E, M = self.R, self.S, self.E, self.M
        valid = self.rr >= 0
        if kind == "alloc":
            c = ctot.long()
            w = headroom_weights_torch(c, self.rr, self.n, R, rounds)
        elif kind == "weights":
            c = local
            w = torch.where(valid, table.long(), torch.zeros_like(self.rr))
        elif kind == "index":
            c = local
            w = (valid & (torch.arange(M, device=local.device)[None] == table.long()[:, None])).long()
        else:
            raise ValueError(kind)
        cw = w.cumsum(1)
        W = cw[:, -1:].clamp(min=1)
        cumA = c[:, None] * cw // W
        prevA = c[:, None] * (cw - w) // W
        hi = torch.minimum((cumA - offs[:, None]).clamp(min=0), local[:, None])
        lo = torch.minimum((prevA - offs[:, None]).clamp(min=0), local[:, None])
        A = (hi - lo).reshape(-1)
        inv = self.keyinv
        cnt = torch.where(inv >= 0, A[inv.clamp(min=0)], torch.zeros_like(inv))
        start = cnt.cumsum(0) - cnt
        if piggy:
            pay = torch.cat([cnt.view(R, S), local[None].expand(R, E)], 1)
        else:
            pay = cnt.view(R, S)
        return cumA, pay, start

    def _plan_triton(self, kind, local, ctot, offs, table, rounds, piggy):
        R, S, E, M = self.R, self.S, self.E, self.M
        dev = local.device
        cumA = torch.empty(E, M, dtype=torch.long, device=dev)
        aloc = torch.empty(E, M, dtype=torch.long, device=dev)
        W_ = S + (E if piggy else 0)
        pay = torch.empty(R, W_, dtype=torch.long, device=dev)
        start = torch.empty(R * S, dtype=torch.long, device=dev)
        K = {"alloc": 0, "weights": 1, "index": 2}[kind]
        c = ctot.long().contiguous() if ctot is not None else local
        tab = table.long().contiguous() if table is not None else local
        _plan_kernel[(1,)](c, offs.contiguous(), local.contiguous(), self.rr, self.n, self.keyinv, tab,
                           cumA, aloc, pay, start, E, M, R, S, W_,
                           KIND=K, ROUNDS=int(rounds) if K == 0 else 0, PIGGY=bool(piggy),
                           BE=self.BE, BM=self.BM, BR=self.BR, BK=self.BK, num_warps=8 if self.BE * self.BM * self.BR > 2048 else 4)
        return cumA, pay, start

    # -------------------------------------------------------------------------------------------
    def assign(self, ids, offs, cumA, start, k):
        ids = ids.long()
        offs = self.zero_e if offs is None else offs.long()
        if self.backend == "triton":
            N = ids.numel()
            send_pos = torch.empty(N, dtype=torch.long, device=ids.device)
            src_tok = torch.empty(N, dtype=torch.long, device=ids.device)
            dst = torch.empty(N, dtype=torch.long, device=ids.device)
            if N:
                BLOCK = min(1024, max(64, _p2(N)))
                _assign_kernel[(self.E,)](ids.contiguous(), cumA, offs.contiguous(), self.rr, self.rs, start,
                                          send_pos, src_tok, dst, N, self.M, self.S, k, BM=self.BM, BLOCK=BLOCK, num_warps=4)
            return send_pos, src_tok, dst
        return self._assign_torch(ids, offs, cumA, start, k)

    def _assign_torch(self, ids, offs, cumA, start, k):
        N = ids.numel()
        occ = occurrence_torch(ids, self.E)
        pos = offs[ids] + occ
        cA = cumA[ids]
        j = (pos[:, None] >= cA).sum(1)
        dst = self.rr[ids, j]
        slot = self.rs[ids, j]
        prev = torch.where(j > 0, cA.gather(1, (j - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(j))
        within = pos - torch.maximum(prev, offs[ids])
        send_pos = start[dst * self.S + slot] + within
        src_tok = torch.empty(N, dtype=torch.long, device=ids.device)
        src_tok[send_pos] = torch.div(torch.arange(N, device=ids.device), k, rounding_mode="floor")
        return send_pos, src_tok, dst


def to_numpy(*ts):
    return [t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t) for t in ts]
