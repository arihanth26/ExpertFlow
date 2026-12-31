"""Shared per-model V2 dispatch state: pass tracking, exchanged-count estimates, host-computed tables
and the adaptive gate. One instance lives on ``EPContext.v2state`` and is shared by every V2 layer.

Consistency: every decision that changes which collectives run (the adaptive gate) depends only on
data that every rank holds identically (histograms received through the count all_to_all, applied in
the same order on every rank) and on deterministic host arithmetic, so ranks never disagree about
whether a layer performs the extra all_gather. ``EF_DEBUG_SYNC=1`` verifies this with an all_reduce.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.distributed as dist

from . import core
from .core import CountState, V2Config

DEBUG_SYNC = os.environ.get("EF_DEBUG_SYNC") == "1"


def attach(ctx, m):
    """Register layer ``m`` (whose ``m.v2`` is set) with the context's shared state, creating a new
    state when none exists or the configuration changed."""
    st = ctx.v2state
    # a layer registering twice means a new arm (set_policy round): start clean so no counts leak
    # from one arm into the next
    if st is None or st.cfg.to_dict() != m.v2.to_dict() or m.layer in st.mods:
        st = V2State(ctx, m.v2)
        ctx.v2state = st
    st.register(m)
    return st


class V2State:
    def __init__(self, ctx, cfg: V2Config):
        self.ctx, self.cfg = ctx, cfg
        self.mods = {}
        self.ids = []
        self.index = {}
        self.counts = None
        self.pass_no = 0
        self.last_layer = None
        self.tables = None  # (kind, device tensor [L, E] or [L, E, M]) or None
        self.use_table = None  # [L] bool: table predicted to beat primary
        self.coef = None
        self.last_refresh_ms = None
        self.log = dict(refresh_ms=[], modes={}, gate_open=0, gate_closed=0)
        self._stack = None
        self._pinned = None

    # ------------------------------------------------------------------ registration
    def register(self, m):
        self.mods[m.layer] = m
        self.ids = sorted(self.mods)
        self.index = {l: i for i, l in enumerate(self.ids)}
        m0 = self.mods[self.ids[0]]
        L, R, E = len(self.ids), self.ctx.world, m0.E
        if self.counts is None or self.counts.H.shape != (L, R, E):
            self.counts = CountState(L, R, E, info=self.cfg.info if self.cfg.info in ("prev", "ema") else "prev",
                                     alpha=self.cfg.alpha)
        self.invalidate()

    def invalidate(self):
        """Placement changed: rebuild stacked tables and drop dispatch tables at the next refresh."""
        self._stack = None
        self.tables = None
        self.use_table = None
        self.coef = None

    def _stacked(self):
        if self._stack is None:
            ps = [self.mods[l].placement for l in self.ids]
            self._stack = core.stack_layer_tables(ps, M=self.ctx.world)
        return self._stack

    # ------------------------------------------------------------------ per layer
    def begin_layer(self, m):
        """Called at the start of every V2 layer call. Returns the mode for this call:
        'primary' | 'fresh' | 'local' | 'table'."""
        cfg = self.cfg
        if self.last_layer is None or m.layer <= self.last_layer:
            self.pass_no += 1
            if cfg.needs_tables and (self.pass_no - 1) % cfg.refresh == 0:
                self.refresh()
        self.last_layer = m.layer
        li = self.index[m.layer]
        R = self.ctx.world
        if m._fd is not None and m._fd.no_replicas:
            mode = "primary"
        elif cfg.mode == "primary":
            mode = "primary"
        elif cfg.mode == "waterfill":
            mode = "fresh" if (cfg.info == "global" and R > 1) else "local"
        elif cfg.mode in ("remap", "remap_local", "split"):
            mode = "table" if self._table_ok(li) else "primary"
        else:  # adaptive
            use = False
            if self.coef is not None and R > 1:
                use, _, _ = core.gate_decision(self.coef, li, float(self.counts.totals.sum()), R, cfg.cost, cfg.margin)
            if DEBUG_SYNC and R > 1:
                t = torch.tensor([float(use)], device=self.ctx.device)
                lo, hi = t.clone(), t.clone()
                dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=self.ctx.group)
                dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=self.ctx.group)
                if lo.item() != hi.item():
                    raise RuntimeError(f"adaptive gate disagreement on layer {m.layer}")
            self.log["gate_open" if use else "gate_closed"] += 1
            if use:
                mode = "fresh"
            elif cfg.fallback != "primary" and self._table_ok(li):
                mode = "table"
            else:
                mode = "primary"
        self.log["modes"][mode] = self.log["modes"].get(mode, 0) + 1
        return mode

    def _table_ok(self, li):
        return self.tables is not None and self.use_table is not None and bool(self.use_table[li])

    def table(self, m):
        kind, t = self.tables
        return kind, t[self.index[m.layer]]

    def observe(self, m, hist):
        self.counts.update(self.index[m.layer], hist)

    # ------------------------------------------------------------------ refresh (host, batched)
    def refresh(self):
        t0 = time.perf_counter()
        cfg, cp = self.cfg, self.cfg.cost
        cs = self.counts
        if not cs.seen.any():
            return
        rr, n, holds = self._stacked()
        H = cs.H
        R = self.ctx.world
        seen = cs.seen
        tab_mode = cfg.mode if cfg.mode != "adaptive" else cfg.fallback
        kind, arr, use = None, None, np.zeros(len(self.ids), bool)
        prim = core.primary_costs(H, rr, cp).max(1)
        if tab_mode in ("remap", "remap_local"):
            j, cost = core.consolidate_tables(H, rr, n, cp)
            if tab_mode == "remap_local":
                jsrc, cost = core.local_preference(H, rr, holds, j, cp, cost)
                j = jsrc[:, self.ctx.rank]
            use = seen & (cost.max(1) <= prim - cfg.min_gain_us)
            kind, arr = "index", np.where(use[:, None], j, 0)
        elif tab_mode == "split":
            w = core.split_tables(H, rr, n, R, cfg.rounds)
            cost = core.split_costs(H, rr, w, cp)
            use = seen & (cost.max(1) <= prim - cfg.min_gain_us)
            kind, arr = "weights", w
        if cfg.mode == "adaptive":
            self.coef = core.gate_coefficients(H, rr, n, R, cp, cfg.rounds)
        if kind is not None:
            self.tables = (kind, self._upload(np.ascontiguousarray(arr, dtype=np.int64)))
            self.use_table = use
        ms = (time.perf_counter() - t0) * 1e3
        self.last_refresh_ms = ms
        self.log["refresh_ms"].append(ms)

    def _upload(self, arr):
        dev = self.ctx.device
        if dev.type != "cuda":
            return torch.from_numpy(arr.copy())
        if self._pinned is None or self._pinned.shape != arr.shape:
            self._pinned = torch.empty(arr.shape, dtype=torch.long, pin_memory=True)
        # safe to reuse: every layer's host sync since the previous upload ordered the stream past it
        self._pinned.numpy()[...] = arr
        return self._pinned.to(dev, non_blocking=True)

    def summary(self):
        rf = self.log["refresh_ms"]
        return dict(cfg=self.cfg.to_dict(), passes=self.pass_no, modes=dict(self.log["modes"]),
                    gate_open=self.log["gate_open"], gate_closed=self.log["gate_closed"],
                    refresh_n=len(rf), refresh_ms_mean=float(np.mean(rf)) if rf else None,
                    refresh_ms_max=float(np.max(rf)) if rf else None,
                    table_layers=int(np.sum(self.use_table)) if self.use_table is not None else 0)
