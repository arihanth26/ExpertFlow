"""Fixed whole-expert assignment on a frozen replica placement, for CPU screening."""
import numpy as np


def make_map(p, activity=None):
    """Balance expected active slots without splitting experts across destinations.

    activity is a vector of calibration-only activation frequencies. Use a uniform
    prior if none is available. Rebuild on placement change, without moving weights.
    """
    rr, _, n = p.replica_table()
    weights = np.ones(p.num_experts) if activity is None else np.asarray(activity, float)
    if weights.shape != (p.num_experts,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("invalid expert weights")
    fixed = n == 1
    loads = np.bincount(rr[fixed, 0], weights[fixed], minlength=p.R)
    mapping = rr[:, 0].copy()
    flexible = np.flatnonzero(~fixed)
    for expert in flexible[np.argsort(-weights[flexible], kind="stable")]:
        choices = rr[expert, :n[expert]]
        dest = choices[loads[choices].argmin()]
        mapping[expert] = dest
        loads[dest] += weights[expert]
    return mapping


def tuple_table(p, activity=None):
    """The same destination, physical slot and replica index for every sender."""
    dst = make_map(p, activity)
    rr, rs, _ = p.replica_table()
    idx = (rr == dst[:, None]).argmax(axis=1)
    slot = rs[np.arange(p.num_experts), idx]
    return np.column_stack((dst, slot, idx))


class WholeDevice:
    """Optional timing adapter. Supply identical calibration counts on all ranks."""

    def __init__(self, p, device, activity=None):
        import torch
        self.p, self.version = p, p.version
        self.table = torch.as_tensor(tuple_table(p, activity), device=device)
        self.policy = "whole"
        self.needs_counts = False
        self.no_replicas = bool((p.replica_table()[2] == 1).all())
        self.fallback_count = 0

    def choose(self, ids, rank, step=0, C=None, token_index=None):
        if self.p.version != self.version:
            raise ValueError("placement changed, rebuild the dispatch table")
        return self.table[ids.long()].unbind(-1)
