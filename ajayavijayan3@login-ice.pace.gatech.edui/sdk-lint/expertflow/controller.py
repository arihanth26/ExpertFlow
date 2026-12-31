"""Slow path: decide when moving expert weights will repay its cost.

Per MoE layer and representative batch b (here: the per-step mean of one decision interval):
    C_b = c0 + c1 * max_r load_r(P, b)                 (grouped expert compute on the busiest rank)
    N_b = n0 + n1 * max_r remote_r(P, b)               (dispatch + combine for the busiest rank)
    t_b = C_b + N_b - rho * min(C_b, N_b)
    J(P) = mean over the last W intervals of t_b + (lambda * M(cur, P) + A) / H
Move only if min_P J(P) < (1 - g) * J(cur). M is the measured exposed copy stall, A the measured
planning time. Coefficients come from calibration runs only (``CostModel.fit``).
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.distributed as dist

from . import placement as pl


@dataclass
class CostModel:
    c0: float = 0.05
    c1: float = 0.002   # ms per assignment on the busiest rank
    n0: float = 0.05
    n1: float = 0.001   # ms per remote assignment on the busiest port
    rho: float = 0.0
    copy_GBps: float = 10.0
    copy_fixed_ms: float = 1.0
    expert_bytes: int = 0
    source: str = "prior (uncalibrated)"
    fit_stats: dict = field(default_factory=dict)

    def layer_ms(self, maxload, maxremote):
        C = self.c0 + self.c1 * maxload
        N = self.n0 + self.n1 * maxremote
        return C + N - self.rho * np.minimum(C, N)

    def predict(self, p: pl.Placement, counts):
        L = pl.rank_loads(p, counts)
        R = p.R
        remote = L * (R - 1) / R  # remote share under source-oblivious dispatch
        return float(self.layer_ms(L.max(), remote.max()))

    def migration_ms(self, cur: pl.Placement, new: pl.Placement):
        moves = [m for m in pl.slot_moves(cur, new)]
        if not moves:
            return 0.0, 0, 0
        per_rank = np.zeros(cur.R)
        for (r, j, e, src) in moves:
            if src != r:
                per_rank[r] += self.expert_bytes
        nbytes = int(per_rank.sum())
        ms = self.copy_fixed_ms + per_rank.max() / (self.copy_GBps * 1e9) * 1e3
        return float(ms), nbytes, len(moves)

    def fit(self, rows, migr=None):
        """rows: array with columns maxload, maxremote, compute_ms, comm_ms, total_ms (rank-max per layer-step)."""
        rows = np.asarray(rows, float)
        rows = rows[np.isfinite(rows).all(1)]
        if len(rows) < 20:
            raise ValueError("not enough calibration rows")
        X = np.c_[np.ones(len(rows)), rows[:, 0]]
        (c0, c1), *_ = np.linalg.lstsq(X, rows[:, 2], rcond=None)
        X = np.c_[np.ones(len(rows)), rows[:, 1]]
        (n0, n1), *_ = np.linalg.lstsq(X, rows[:, 3], rcond=None)
        C = c0 + c1 * rows[:, 0]
        N = n0 + n1 * rows[:, 1]
        best = None
        for rho in np.linspace(0, 1, 21):
            pred = C + N - rho * np.minimum(C, N)
            err = np.mean((pred - rows[:, 4]) ** 2)
            if best is None or err < best[0]:
                best = (err, rho)
        self.c0, self.c1, self.n0, self.n1, self.rho = map(float, (c0, c1, n0, n1, best[1]))
        pred = self.layer_ms(rows[:, 0], rows[:, 1])
        resid = pred - rows[:, 4]
        self.fit_stats = dict(n=int(len(rows)), mae_ms=float(np.abs(resid).mean()), mape=float(np.mean(np.abs(resid) / np.maximum(rows[:, 4], 1e-6))),
                              r2=float(1 - resid.var() / max(rows[:, 4].var(), 1e-12)))
        if migr is not None and len(migr) >= 2:
            migr = np.asarray(migr, float)  # columns: bytes_max_rank, stage_ms
            X = np.c_[np.ones(len(migr)), migr[:, 0]]
            (a, b), *_ = np.linalg.lstsq(X, migr[:, 1], rcond=None)
            self.copy_fixed_ms = float(max(a, 0.0))
            self.copy_GBps = float(1.0 / max(b, 1e-15) / 1e9 * 1e3) if b > 0 else self.copy_GBps
        self.source = "calibration fit"
        return self

    def to_json(self):
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, s):
        return cls(**json.loads(s))


POLICY_PRESETS = {
    # name: (W in intervals, lambda, guard)
    "conservative": (1, 2.0, 0.07),
    "speed": (1, 1.0, 0.07),
    "smoothed": (2, 1.0, 0.07),
    "guard3": (1, 2.0, 0.03),
    "noguard": (1, 2.0, 0.0),
    "nocharge": (1, 0.0, 0.07),  # ablation: ignores copy cost when choosing; stalls still count
}


class PlacementController:
    """Runs identically on all ranks inside ``Engine.run``; rank 0 decides and broadcasts."""

    def __init__(self, moe: dict, ctx, cost: CostModel, H: int, preset: str = "conservative", mode: str = "active",
                 max_moves: int = 4, warmup_steps: int = 0):
        self.moe, self.ctx, self.cost, self.H = moe, ctx, cost, H
        self.Wn, self.lam, self.g = POLICY_PRESETS[preset]
        self.preset, self.mode, self.max_moves, self.warmup = preset, mode, max_moves, warmup_steps
        self.layers = sorted(moe)
        self.E = moe[self.layers[0]].E
        self.window = deque(maxlen=self.Wn)
        self.plan_ms_ema = 0.0
        self.log = []
        for m in moe.values():
            m.count_acc = torch.zeros(self.E, dtype=torch.long, device=ctx.device)

    def after_step(self, step):
        if self.mode == "off" or step % self.H or step < self.warmup:
            return
        ctx = self.ctx
        t0 = time.perf_counter()
        cnt = torch.stack([self.moe[l].count_acc for l in self.layers]).double()
        for l in self.layers:
            self.moe[l].count_acc.zero_()
        if ctx.world > 1:
            dist.all_reduce(cnt)
        per_step = (cnt / self.H).cpu().numpy()
        self.window.append(per_step)
        L, R, S = len(self.layers), ctx.world, self.moe[self.layers[0]].S
        decision = torch.full((L, R, S), -2, dtype=torch.long, device=ctx.device)
        meta = []
        if ctx.rank == 0:
            for i, l in enumerate(self.layers):
                cur = self.moe[l].placement
                hist = list(self.window)
                forecast = np.mean([h[i] for h in hist], 0)
                cands = pl.candidates(cur, forecast, max_moves=self.max_moves)
                A = self.plan_ms_ema / max(L, 1)
                def J(P):
                    t = np.mean([self.cost.predict(P, h[i]) for h in hist])
                    mig, nb, nm = self.cost.migration_ms(cur, P)
                    return t + (self.lam * mig + A) / self.H, t, mig, nb, nm
                jc, tc, _, _, _ = J(cur)
                best = (jc, tc, 0.0, 0, 0, cur)
                for P in cands[1:]:
                    j, t, mig, nb, nm = J(P)
                    if j < best[0]:
                        best = (j, t, mig, nb, nm, P)
                move = best[5] is not cur and best[0] < (1 - self.g) * jc
                if move:
                    decision[i] = torch.as_tensor(pl.align_slots(cur, best[5]).slots, device=ctx.device)
                meta.append(dict(layer=l, J_cur=jc, J_best=best[0], t_cur=tc, t_best=best[1], mig_ms_pred=best[2],
                                 bytes_pred=best[3], moves_pred=best[4], move=bool(move), n_cands=len(cands)))
        plan_ms = torch.tensor([(time.perf_counter() - t0) * 1e3], device=ctx.device, dtype=torch.float64)
        if ctx.world > 1:
            dist.broadcast(decision, 0)
            dist.broadcast(plan_ms, 0)
        self.plan_ms_ema = 0.7 * self.plan_ms_ema + 0.3 * float(plan_ms.item()) if self.plan_ms_ema else float(plan_ms.item())
        rec = dict(step=step, plan_ms=float(plan_ms.item()), mode=self.mode, layers=[])
        dec = decision.cpu().numpy()
        for i, l in enumerate(self.layers):
            if dec[i, 0, 0] == -2:
                continue
            new = pl.Placement(dec[i], self.E, self.moe[l].placement.version + 1)
            entry = dict(layer=l, applied=False)
            if self.mode == "active":
                staged, info = self.moe[l].stage(new)
                entry.update(info)
                if staged is not None:
                    self.moe[l].commit(staged)
                    entry["applied"] = True
            rec["layers"].append(entry)
        rec["control_ms"] = (time.perf_counter() - t0) * 1e3
        if ctx.rank == 0:
            rec["meta"] = meta
        self.log.append(rec)


def choose_interval(move_ms: float, saving_per_step_ms: float, persistence_steps: float | None = None):
    """H near measured break-even M / positive per-step saving, rounded up. Returns (H, note)."""
    if saving_per_step_ms <= 0:
        return None, "no positive per-step saving: keep the map static"
    H = int(np.ceil(move_ms / saving_per_step_ms))
    note = f"break-even {move_ms:.2f} ms / {saving_per_step_ms:.4f} ms per step"
    if persistence_steps is not None and H > persistence_steps:
        note += f"; exceeds measured demand persistence ({persistence_steps:.0f} steps): leave map unchanged"
    return max(H, 1), note
