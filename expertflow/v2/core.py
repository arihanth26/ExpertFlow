"""V2 dispatch: NumPy references and host-side planning.

Everything here is exact integer arithmetic where device code must agree with it bit for bit
(allocation, assignment, packing). Host-only planning (tables, cost model, gates) uses floats but
is deterministic, so every rank computes the same decision from the same (exchanged) counts.

Vocabulary
  assignment   one (token, top-k slot) pair; N = T * k per source rank.
  replica      one of the identical copies of a logical expert, indexed 0..n_e-1 in rank order
               (``Placement.replica_table``). Replica 0 is the primary.
  cumA[e, m]   cumulative allocation of expert e's assignments to replicas 0..m, in *position
               space*: an assignment at position pos (= offs[e] + occurrence) goes to replica
               j = #{m : pos >= cumA[e, m]}. cumA[e, n_e - 1] = total count of e.
  offs[e]      this source rank's first position for expert e (0 when deciding from local counts;
               the number of e-assignments on lower source ranks when deciding from global counts).

Mechanisms
  one-pass allocation    headroom-proportional split from a single integer water level over ranks,
                         optional multiplicative correction rounds, cumulative floor rounding.
                         Fixed shapes, no data-dependent loops, no float rounding differences.
  fused assignment       replica choice + occurrence + destination key + send position (a counting
                         sort that equals a stable sort by key) in one pass.
  dispatch tables        per layer, computed on the host once per refresh period from counts that
                         ride along the existing count all_to_all (one step stale, or EMA): the hot
                         path then costs no extra collective and no extra host sync.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from ..dispatch import occurrence_index
from ..placement import Placement

MODES = ("primary", "waterfill", "remap", "remap_local", "split", "adaptive")
Q = 1 << 20  # fixed-point scale for correction rounds


# ------------------------------------------------------------------------------------------------
# Configuration and cost model
# ------------------------------------------------------------------------------------------------

@dataclass
class CostParams:
    """Per-rank critical-path cost model for one MoE layer, in microseconds.

    cost_r = a_slot * active_slots_r + b_tok * assignments_r + c_remote * (remote_in_r + remote_out_r)

    Defaults are priors, not measurements (``measured=False``); ``profile_run`` fits them on GPU.
    a_slot covers weight reads and per-slot kernel launches, which dominate small decode batches.
    """
    a_slot_us: float = 20.0
    b_tok_us: float = 0.1
    c_remote_us: float = 0.5
    gather_us: float = 60.0   # extra all_gather of [R, E] counts (fresh global information)
    decide_us: float = 30.0   # one-pass allocation + fused assignment, per layer
    act_thr: float = 0.5      # expected count above which a slot is counted active
    measured: bool = False
    source: str = "prior"

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        if isinstance(d, CostParams):
            return d
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self):
        return asdict(self)


@dataclass
class V2Config:
    """Opt-in V2 dispatch configuration (arm field ``v2``).

    mode
      primary      fused V2 pipeline, every assignment to replica 0 (isolates pipeline gains).
      waterfill    one-pass integer allocation from fresh counts; info='global' adds one all_gather
                   per layer, info='local' uses only this rank's counts (no extra collective).
      remap        host table from exchanged (stale or EMA) counts: each expert served by one chosen
                   replica (whole-expert consolidation, no extra weight reads). No extra collective.
      remap_local  remap plus communication-aware local preference: a source rank keeps its tokens on
                   its own copy when the predicted transfer saving exceeds the added compute.
      split        host table of headroom-proportional split fractions from exchanged counts.
      adaptive     per layer and pass: fresh global waterfill only when the predicted critical-path
                   saving exceeds margin x (gather + decide) cost, else ``fallback``. The gate uses
                   only information every rank holds identically, so collectives stay matched.
    info       waterfill: global | local; tables: prev | ema
    """
    mode: str = "primary"
    info: str = "global"
    alpha: float = 0.5
    refresh: int = 1
    rounds: int = 1
    backend: str = "auto"
    margin: float = 1.0
    min_gain_us: float = 0.0
    fallback: str = "remap"
    compute: str = "loop"
    bmm_waste: float = 2.0
    cost: CostParams = field(default_factory=CostParams)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown v2 mode {self.mode}")
        if self.mode == "waterfill" and self.info not in ("global", "local"):
            raise ValueError("waterfill info must be global or local")
        if self.mode in ("remap", "remap_local", "split") and self.info not in ("prev", "ema"):
            self.info = "ema" if self.info == "ema" else "prev"
        if self.fallback not in ("remap", "primary", "split"):
            raise ValueError("fallback must be remap, primary or split")
        if self.compute not in ("loop", "bmm", "auto", "grouped"):
            raise ValueError("compute must be loop, bmm, auto or grouped")
        if self.backend not in ("torch", "triton", "auto"):
            raise ValueError("backend must be torch, triton or auto")
        self.cost = CostParams.from_dict(self.cost)
        self.refresh = max(1, int(self.refresh))

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return None
        if isinstance(d, V2Config):
            return d
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def needs_tables(self) -> bool:
        return self.mode in ("remap", "remap_local", "split") or (self.mode == "adaptive")

    @property
    def piggyback(self) -> bool:
        """Counts ride along the count all_to_all (needed for tables and for the adaptive gate)."""
        return self.needs_tables

    def to_dict(self):
        d = asdict(self)
        d["cost"] = self.cost.to_dict()
        return d


# ------------------------------------------------------------------------------------------------
# Placement tables padded to a fixed replica width M (= R by default: no rank holds two copies)
# ------------------------------------------------------------------------------------------------

def padded_tables(p: Placement, M: int | None = None):
    """(rr[E, M], rs[E, M], n[E], keyinv[R*S]) with -1 padding.

    keyinv[r*S + s] = e*M + m for the replica (e, m) living in slot s of rank r, -1 for an empty slot.
    """
    rr0, rs0, n = p.replica_table()
    E = p.num_experts
    M = M or p.R
    if rr0.shape[1] > M:
        raise ValueError("M smaller than the replica count")
    rr = -np.ones((E, M), np.int64)
    rs = -np.ones((E, M), np.int64)
    rr[:, :rr0.shape[1]] = rr0
    rs[:, :rs0.shape[1]] = rs0
    keyinv = -np.ones(p.R * p.S, np.int64)
    v = rr >= 0
    ee, mm = np.nonzero(v)
    keyinv[rr[v] * p.S + rs[v]] = ee * M + mm
    return rr, rs, n.astype(np.int64), keyinv


# ------------------------------------------------------------------------------------------------
# One-pass integer allocation (reference for the torch and Triton planners)
# ------------------------------------------------------------------------------------------------

def _fix_zero_rows(w, valid):
    z = (w.sum(-1, keepdims=True) == 0)
    return np.where(z & valid, 1, w).astype(np.int64)


def headroom_weights(ctot, rr, n, R, rounds=1, bias=None):
    """Integer replica weights w[..., E, M] from demand ``ctot[..., E]``.

    1. base[r] = demand of single-copy experts on rank r (+ optional bias).
    2. Water level over ranks for the flexible demand F: largest k such that the k least loaded
       ranks all sit below level = (F + sum of their bases) / k. Headroom is scaled by k so it stays
       integer: h[r] = max(F + P_k - k * base[r], 0).
    3. w[e, m] = h[rank of replica m]; experts whose replicas all lack headroom split evenly.
    4. ``rounds`` multiplicative corrections: inflow I[r] under the current proportional split;
       w[e, m] *= h[r] / I[r] (Q16 fixed point, capped), then each row is renormalized to Q.
    5. Guard: if the resulting integer allocation's busiest rank exceeds primary dispatch's, fall back
       to primary weights (so a fresh decision never predicts worse than doing nothing).
    Leading batch dimensions (layers) are supported.
    """
    ctot = np.asarray(ctot, np.int64)
    rr = np.asarray(rr, np.int64)
    n = np.asarray(n, np.int64)
    squeeze = ctot.ndim == 1
    if squeeze:
        ctot, rr, n = ctot[None], rr[None], n[None]
        if bias is not None:
            bias = np.asarray(bias, np.int64)[None]
    L, E, M = rr.shape
    valid = rr >= 0
    rrc = np.maximum(rr, 0)
    single = n == 1
    lidx = np.broadcast_to(np.arange(L)[:, None], (L, E))
    base = np.zeros((L, R), np.int64)
    np.add.at(base, (lidx[single], rrc[..., 0][single]), ctot[single])
    if bias is not None:
        base = base + bias
    F = np.where(single, 0, ctot).sum(1)
    srt = np.sort(base, 1)
    P = np.cumsum(srt, 1)
    kk = np.arange(1, R + 1)
    ok = (F[:, None] + P) >= kk[None] * srt
    kstar = R - np.argmax(ok[:, ::-1], 1)
    lvl = F + P[np.arange(L), kstar - 1]
    h = np.maximum(lvl[:, None] - kstar[:, None] * base, 0)
    hg = np.take_along_axis(h, rrc.reshape(L, -1), 1).reshape(L, E, M)
    w = _fix_zero_rows(np.where(valid, hg, 0), valid)
    lidx3 = np.broadcast_to(np.arange(L)[:, None, None], (L, E, M))
    for _ in range(rounds):
        W = np.maximum(w.sum(2, keepdims=True), 1)
        x = np.where(single[..., None] | ~valid, 0, ctot[..., None] * w // W)
        I = np.zeros((L, R), np.int64)
        np.add.at(I, (lidx3, rrc), x)
        ratio = np.minimum((h << 16) // np.maximum(I, 1), 1 << 20)
        rg = np.take_along_axis(ratio, rrc.reshape(L, -1), 1).reshape(L, E, M)
        w = np.where(valid, w * rg, 0)
        mx = np.maximum(w.max(2, keepdims=True), 1)
        w = _fix_zero_rows(w * Q // mx, valid)
    # guard: the integer allocation must not leave the busiest rank worse off than primary dispatch
    # (the level ignores which ranks hold replicas, so a split can overshoot); compare exact integer loads
    A = np.diff(np.concatenate([np.zeros((L, E, 1), np.int64), cum_alloc(ctot, w)], 2), axis=2)
    la = np.zeros((L, R), np.int64)
    np.add.at(la, (lidx3, rrc), np.where(valid, A, 0))
    lp = np.zeros((L, R), np.int64)
    np.add.at(lp, (lidx, rrc[..., 0]), ctot)
    worse = la.max(1) > lp.max(1)
    prim = (np.arange(M) == 0)[None, None, :] & valid
    w = np.where(worse[:, None, None], prim.astype(np.int64), w)
    return w[0] if squeeze else w


def cum_alloc(c, w):
    """cumA[..., E, M] = floor(c * cumsum(w) / sum(w)); last column equals c exactly."""
    c = np.asarray(c, np.int64)
    cw = np.cumsum(np.asarray(w, np.int64), -1)
    W = np.maximum(cw[..., -1:], 1)
    return c[..., None] * cw // W


def index_weights(j, M):
    """One-hot weights [..., E, M] for a replica index table j[..., E]."""
    j = np.asarray(j, np.int64)
    return (np.arange(M) == j[..., None]).astype(np.int64)


def local_alloc(cumA, offs, local):
    """A_loc[E, M]: this rank's assignments of each expert per replica."""
    cumA = np.asarray(cumA, np.int64)
    hi = np.clip(cumA - offs[:, None], 0, local[:, None])
    lo = np.concatenate([np.zeros((len(local), 1), np.int64), hi[:, :-1]], 1)
    return hi - lo


def assign_ref(ids, offs, cumA, rr, rs, keyinv, R, S, k):
    """Reference fused assignment for one source rank.

    Returns dict(idx, dst, slot, key, send_pos, src_tok, cnt[R*S], start[R*S]). ``send_pos`` is
    identical to the inverse of a stable argsort by key; ``src_tok[p]`` is the token whose hidden
    state goes to send position p.
    """
    ids = np.asarray(ids, np.int64)
    E = rr.shape[0]
    N = len(ids)
    offs = np.asarray(offs, np.int64)
    local = np.bincount(ids, minlength=E).astype(np.int64)
    occ = occurrence_index(ids) if N else np.zeros(0, np.int64)
    pos = offs[ids] + occ
    j = (pos[:, None] >= cumA[ids]).sum(1)
    dst = rr[ids, j]
    slot = rs[ids, j]
    key = dst * S + slot
    A = local_alloc(cumA, offs, local).reshape(-1)
    cnt = np.where(keyinv >= 0, A[np.maximum(keyinv, 0)], 0)
    start = np.cumsum(cnt) - cnt
    prev = np.where(j > 0, cumA[ids, np.maximum(j - 1, 0)], 0)
    within = pos - np.maximum(prev, offs[ids])
    send_pos = start[key] + within
    src_tok = np.empty(N, np.int64)
    src_tok[send_pos] = np.arange(N) // k
    return dict(idx=j, dst=dst, slot=slot, key=key, send_pos=send_pos, src_tok=src_tok, cnt=cnt, start=start,
                local=local)


def plan_ref(kind, ids, rank, R, S, k, rr, rs, n, keyinv, C=None, w=None, j=None, rounds=1):
    """End-to-end reference decision for one source rank.

    kind: 'alloc_global' (C [R, E] all ranks' counts), 'alloc_local', 'weights' (w [E, M]),
          'index' (j [E]), 'primary'.
    """
    ids = np.asarray(ids, np.int64)
    E, M = rr.shape
    local = np.bincount(ids, minlength=E).astype(np.int64)
    offs = np.zeros(E, np.int64)
    if kind == "alloc_global":
        C = np.asarray(C, np.int64)
        ctot = C.sum(0)
        offs = (np.cumsum(C, 0) - C)[rank]
        cumA = cum_alloc(ctot, headroom_weights(ctot, rr, n, R, rounds))
    elif kind == "alloc_local":
        cumA = cum_alloc(local, headroom_weights(local, rr, n, R, rounds))
    elif kind == "weights":
        cumA = cum_alloc(local, w)
    elif kind == "index":
        cumA = cum_alloc(local, index_weights(j, M))
    elif kind == "primary":
        cumA = cum_alloc(local, index_weights(np.zeros(E, np.int64), M))
    else:
        raise ValueError(kind)
    out = assign_ref(ids, offs, cumA, rr, rs, keyinv, R, S, k)
    out["cumA"] = cumA
    return out


# ------------------------------------------------------------------------------------------------
# Host-side dispatch tables (batched over layers)
# ------------------------------------------------------------------------------------------------

def stack_layer_tables(placements, M=None):
    """Stacked [L, E, M] rr, [L, E] n and [L, E, R] holds for a list of placements."""
    M = M or placements[0].R
    rr = np.stack([padded_tables(p, M)[0] for p in placements])
    n = np.stack([p.replica_table()[2] for p in placements]).astype(np.int64)
    holds = np.stack([p.holds() for p in placements])
    return rr, n, holds


def _costs(cp: CostParams, tok, act, rin, rout):
    return cp.a_slot_us * act + cp.b_tok_us * tok + cp.c_remote_us * (rin + rout)


def primary_costs(H, rr, cp: CostParams):
    """Predicted per-rank cost [L, R] when every assignment goes to replica 0.

    H: [L, R, E] expected per-source counts.
    """
    L, R, E = H.shape
    c = H.sum(1)
    dest = np.maximum(rr[..., 0], 0)  # [L, E]
    li = np.broadcast_to(np.arange(L)[:, None], (L, E))
    tok = np.zeros((L, R))
    np.add.at(tok, (li, dest), c)
    act = np.zeros((L, R))
    np.add.at(act, (li, dest), (c > cp.act_thr).astype(float))
    own = np.take_along_axis(H, dest[:, None, :], 1)[:, 0]  # H[l, dest_e, e]
    rin = np.zeros((L, R))
    np.add.at(rin, (li, dest), c - own)
    total_src = H.sum(2)  # [L, R]
    kept = np.zeros((L, R))
    np.add.at(kept, (li, dest), own)
    rout = total_src - kept
    return _costs(cp, tok, act, rin, rout)


def consolidate_tables(H, rr, n, cp: CostParams):
    """Whole-expert replica choice per layer (same for every source rank).

    Single-copy experts are fixed; flexible experts, busiest first, go to the replica rank with the
    lowest resulting cost (active slots, assignments, remote traffic in and out). Vectorized over
    layers: one iteration per flexible-expert rank position.
    Returns (j[L, E] replica index, cost[L, R]).
    """
    H = np.asarray(H, float)
    L, R, E = H.shape
    c = H.sum(1)
    valid = rr >= 0
    rrc = np.maximum(rr, 0)
    single = n == 1
    li = np.broadcast_to(np.arange(L)[:, None], (L, E))
    j = np.zeros((L, E), np.int64)
    tok = np.zeros((L, R))
    act = np.zeros((L, R))
    rin = np.zeros((L, R))
    rout = np.zeros((L, R))
    d0 = rrc[..., 0]
    own0 = np.take_along_axis(H, d0[:, None, :], 1)[:, 0]
    sm = single
    np.add.at(tok, (li[sm], d0[sm]), c[sm])
    np.add.at(act, (li[sm], d0[sm]), (c[sm] > cp.act_thr).astype(float))
    np.add.at(rin, (li[sm], d0[sm]), c[sm] - own0[sm])
    # remote out of single experts: per source s, H[l, s, e] for e not on s
    on_s = (d0[:, None, :] == np.arange(R)[None, :, None])  # [L, R, E]
    rout += (H * (sm[:, None, :] & ~on_s)).sum(2)
    # flexible experts sorted by demand (desc), ties by expert id
    key = np.where(single, -np.inf, c - 1e-9 * np.arange(E)[None])
    order = np.argsort(-key, 1, kind="stable")
    nflex = (~single).sum(1)
    Fmax = int(nflex.max()) if L else 0
    lr = np.arange(L)
    for i in range(Fmax):
        e = order[:, i]
        ok = i < nflex
        ce = c[lr, e]
        cand = rrc[lr, e]  # [L, M]
        cv = valid[lr, e]
        hl = H[lr[:, None], cand, e[:, None]]  # [L, M] own share at candidate rank
        newc = _costs(cp, np.take_along_axis(tok, cand, 1) + ce[:, None],
                      np.take_along_axis(act, cand, 1) + (ce > cp.act_thr)[:, None],
                      np.take_along_axis(rin, cand, 1) + ce[:, None] - hl, np.take_along_axis(rout, cand, 1))
        newc = np.where(cv, newc, np.inf)
        jj = np.argmin(newc, 1)
        jj = np.where(ok, jj, 0)
        j[lr, e] = np.where(ok, jj, j[lr, e])
        r = cand[lr, jj]
        ce_ok = np.where(ok, ce, 0.0)
        tok[lr, r] += ce_ok
        act[lr, r] += np.where(ok & (ce > cp.act_thr), 1.0, 0.0)
        hr = H[lr, r, e]
        rin[lr, r] += np.where(ok, ce - hr, 0.0)
        src_out = np.where(ok[:, None], H[lr, :, e], 0.0)  # [L, R]
        src_out[lr, r] = 0.0
        rout += src_out
    return j, _costs(cp, tok, act, rin, rout)


def local_preference(H, rr, holds, j, cp: CostParams, cost):
    """Communication-aware refinement: per source rank s and expert e with a local copy on s, keep
    s's assignments local when 2 * c_remote * h (out and back) exceeds the added compute
    b * h + a (if the local slot is not already active), and the local rank stays below the layer's
    current bottleneck. Returns per-source replica tables jsrc[L, R, E] and updated cost."""
    H = np.asarray(H, float)
    L, R, E = H.shape
    jsrc = np.broadcast_to(j[:, None, :], (L, R, E)).copy()
    rrc = np.maximum(rr, 0)
    chosen = np.take_along_axis(rrc, j[..., None], 2)[..., 0]  # [L, E]
    # replica index of the local copy of e on s (if any)
    loc = np.argmax(rr[:, None, :, :] == np.arange(R)[None, :, None, None], 3)  # [L, R, E]
    has = holds.transpose(0, 2, 1)  # [L, R(s), E]
    s_ar = np.arange(R)[None, :, None]
    cand = has & (chosen[:, None, :] != s_ar) & (H > 0)
    # active local slot already? (another source or consolidation uses it) -- approximated by chosen == s
    gain = 2 * cp.c_remote_us * H - cp.b_tok_us * H - cp.a_slot_us
    cand &= gain > 0
    cost = cost.copy()
    if not cand.any():
        return jsrc, cost
    l_i, s_i, e_i = np.nonzero(cand)
    g = gain[l_i, s_i, e_i]
    o = np.lexsort((-g, s_i, l_i))
    l_i, s_i, e_i, g = l_i[o], s_i[o], e_i[o], g[o]
    add = cp.b_tok_us * H[l_i, s_i, e_i] + cp.a_slot_us - cp.c_remote_us * H[l_i, s_i, e_i]  # net change on s
    grp = l_i * R + s_i
    start = np.r_[0, np.flatnonzero(np.diff(grp)) + 1]
    sizes = np.diff(np.r_[start, len(add)])

    def in_group(cum):  # running sum restarted at each group start
        gb = np.where(start > 0, cum[np.maximum(start - 1, 0)], 0)
        return cum - np.repeat(gb, sizes)

    bott = cost.max(1)
    acc = cost[l_i, s_i] + in_group(np.cumsum(add)) <= bott[l_i]
    # accept a prefix per group only (stop at the first rejection)
    acc = in_group(np.cumsum(~acc)) == 0
    la, sa, ea = l_i[acc], s_i[acc], e_i[acc]
    jsrc[la, sa, ea] = loc[la, sa, ea]
    h = H[la, sa, ea]
    np.add.at(cost, (la, sa), cp.b_tok_us * h + cp.a_slot_us - cp.c_remote_us * h)
    tgt = chosen[la, ea]
    np.add.at(cost, (la, tgt), -(cp.b_tok_us + cp.c_remote_us) * h)
    return jsrc, cost


def split_tables(H, rr, n, R, rounds=1, scale=16):
    """Headroom-proportional split weights [L, E, M] from expected counts (same for every source)."""
    c = np.rint(np.asarray(H, float).sum(1) * scale).astype(np.int64)
    return headroom_weights(c, rr, n, R, rounds)


def split_costs(H, rr, w, cp: CostParams):
    """Predicted per-rank cost [L, R] when every source splits by weights w[L, E, M]."""
    H = np.asarray(H, float)
    L, R, _ = H.shape
    frac = w / np.maximum(w.sum(2, keepdims=True), 1)
    flows = H[..., None] * frac[:, None]  # [L, R(src), E, M]
    rrc = np.maximum(rr, 0)
    dest = np.broadcast_to(rrc[:, None], flows.shape)
    li = np.broadcast_to(np.arange(L)[:, None, None, None], flows.shape)
    si = np.broadcast_to(np.arange(R)[None, :, None, None], flows.shape)
    tok = np.zeros((L, R))
    np.add.at(tok, (li, dest), flows)
    remote = flows * (dest != si)
    rin = np.zeros((L, R))
    np.add.at(rin, (li, dest), remote)
    rout = remote.sum((2, 3))
    inflow = flows.sum(1)  # [L, E, M]
    act = np.zeros((L, R))
    np.add.at(act, (np.broadcast_to(np.arange(L)[:, None, None], inflow.shape), rrc), (inflow > cp.act_thr).astype(float))
    return _costs(cp, tok, act, rin, rout)


# ------------------------------------------------------------------------------------------------
# Count state and adaptive gate
# ------------------------------------------------------------------------------------------------

class CountState:
    """Per-layer estimate of per-source expert counts from exchanged histograms.

    info='prev': last observed histogram; info='ema': exponential smoothing with weight alpha on new
    data. Passes with no tokens anywhere (idle steps) do not update the estimate.
    """

    def __init__(self, L, R, E, info="prev", alpha=0.5):
        self.H = np.zeros((L, R, E))
        self.seen = np.zeros(L, bool)
        self.info, self.alpha = info, alpha
        self.totals = np.zeros(R)  # most recent per-rank assignment totals (any layer)

    def update(self, li, hist):
        hist = np.asarray(hist, float)
        tot = hist.sum(1)
        self.totals = tot
        if tot.sum() == 0:
            return
        if self.info == "ema" and self.seen[li]:
            self.H[li] = (1 - self.alpha) * self.H[li] + self.alpha * hist
        else:
            self.H[li] = hist
        self.seen[li] = True


def gate_coefficients(H, rr, n, R, cp: CostParams, rounds=1):
    """Per-layer quantities for the adaptive gate, computed at refresh time.

    share_p[l]: busiest rank's share of assignments under primary dispatch (expected counts);
    share_b[l]: busiest rank's share under the split a fresh allocation would approach;
    dact[l]:    extra active slots on the busiest rank caused by splitting (weight reads).
    """
    c = np.asarray(H, float).sum(1)
    tot = np.maximum(c.sum(1), 1e-9)
    L, E = c.shape
    li = np.broadcast_to(np.arange(L)[:, None], (L, E))
    d0 = np.maximum(rr[..., 0], 0)
    tp = np.zeros((L, R))
    np.add.at(tp, (li, d0), c)
    w = split_tables(H, rr, n, R, rounds)
    frac = w / np.maximum(w.sum(2, keepdims=True), 1)
    tb = np.zeros((L, R))
    np.add.at(tb, (np.broadcast_to(np.arange(L)[:, None, None], w.shape), np.maximum(rr, 0)), c[..., None] * frac * (rr >= 0))
    ap = np.zeros((L, R))
    np.add.at(ap, (li, d0), (c > cp.act_thr).astype(float))
    ab = np.zeros((L, R))
    np.add.at(ab, (np.broadcast_to(np.arange(L)[:, None, None], w.shape), np.maximum(rr, 0)), ((c[..., None] * frac > cp.act_thr) & (rr >= 0)).astype(float))
    return dict(share_p=tp.max(1) / tot, share_b=tb.max(1) / tot, dact=np.maximum(ab.max(1) - ap.max(1), 0))


def gate_decision(coef, li, N_total, R, cp: CostParams, margin=1.0):
    """Use fresh global dispatch on layer li when the predicted saving exceeds margin x overhead.

    N_total: global assignments in this pass (identical on every rank). Primary's busiest rank gets
    its expected share plus a sampling-noise term sqrt(2 ln R) * sqrt(N * share); the fresh split
    approaches max(share_b, 1/R) with no noise term. Returns (use_fresh, saving_us, overhead_us).
    """
    if N_total <= 0:
        return False, 0.0, cp.gather_us + cp.decide_us
    sp = coef["share_p"][li]
    sb = max(coef["share_b"][li], 1.0 / R)
    z = math.sqrt(2 * math.log(max(R, 2)))
    prim = N_total * sp + z * math.sqrt(N_total * sp)
    bal = N_total * sb
    saving = cp.b_tok_us * (prim - bal) - cp.a_slot_us * coef["dact"][li]
    over = cp.gather_us + cp.decide_us
    return bool(saving > margin * over), float(saving), float(over)


def imbalance(loads):
    loads = np.asarray(loads, float)
    m = loads.mean()
    return float(loads.max() / m) if m > 0 else 1.0
