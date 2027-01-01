"""Experimental local-first replica lookup. No collectives or sorting at dispatch.

Build once per placement version and source rank outside the timed fast path.
Rebuild after any placement change. No engine defaults are changed here.
"""
from __future__ import annotations

import numpy as np

from .placement import Placement


def build_lookup(p: Placement, rank: int, phases: int = 8) -> np.ndarray:
    """[phase, expert] -> replica index. Fixed phases approximate rotation for uneven copy counts."""
    if not 0 <= rank < p.R or phases < 1:
        raise ValueError("bad source rank or phase count")
    rr, _, n = p.replica_table()
    phase = np.arange(phases, dtype=np.int64)[:, None]
    # Use different starting copies across both experts and senders.
    offsets = (np.arange(p.num_experts, dtype=np.int64) * 2654435769 + rank) & 0xFFFFFFFF
    local = rr == rank
    return np.where(local.any(axis=1), local.argmax(axis=1), (phase + offsets) % n)


def choose_np(table, ids, token_index, step):
    """ids and token_index are equally shaped integer arrays for one sender."""
    return table[(token_index + step) % len(table), ids]


class DeviceLookup:
    """Optional Torch adapter with the TorchDispatcher.choose return convention.

    Keep one object per sender per placement. Caller supplies the existing device-local
    token index, repeated per top-k assignment. No token counters are copied to host.
    """

    def __init__(self, p: Placement, rank: int, device, phases: int = 8):
        import torch

        self.version = p.version
        self.rank = rank
        self.p = p
        self.policy = "lookup"
        self.no_replicas = bool((p.replica_table()[2] == 1).all())
        self.fallback_count = 0
        self.table = torch.as_tensor(build_lookup(p, rank, phases), device=device)
        rr, rs, _ = p.replica_table()
        self.rr = torch.as_tensor(rr, device=device)
        self.rs = torch.as_tensor(rs, device=device)

    @property
    def needs_counts(self):
        return False

    def choose(self, ids, rank, step=0, C=None, token_index=None):
        if rank != self.rank or self.version != self.p.version:
            raise ValueError("rebuild lookup on rank or placement change")
        if token_index is None or token_index.shape != ids.shape:
            raise ValueError("supply per-assignment local token indices")
        ids = ids.long()
        idx = self.table[(token_index.long() + step) % self.table.shape[0], ids]
        return self.rr[ids, idx], self.rs[ids, idx], idx
