"""Distributed expert-parallel MoE layer with replica dispatch and two-phase weight migration.

Each rank keeps attention and the router for its own tokens (data-parallel attention) and S expert
slots. Per step and layer:
  router -> (optional) count exchange -> replica choice -> all-to-all dispatch -> per-slot expert
  compute -> all-to-all return -> ordered fp32 combine.
The only host synchronization is one small tensor read per layer to size the variable all-to-all.

Weight migration is two-phase: ``stage`` copies weights for changed slots into separate buffers with
point-to-point transfers and verifies checksums on every rank; ``commit`` installs them between steps.
If any rank fails, all ranks keep the old map (rollback). Old weights are untouched until commit.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .dispatch import TorchDispatcher
from .placement import Placement, slot_moves

import os
DEBUG_SYNC = os.environ.get("EF_DEBUG_SYNC") == "1"

PHASES = ("router", "info", "decide", "pack", "a2a_counts", "a2a_dispatch", "compute", "a2a_combine", "combine")


@dataclass
class EPContext:
    rank: int
    world: int
    device: torch.device
    group: object = None
    step: int = 0
    profile: bool = False
    valid: torch.Tensor | None = None  # optional [T] bool mask of real (non-pad) tokens
    record_routes: bool = False
    routes: list = field(default_factory=list)
    fail_next_stage: bool = False

    def is_cuda(self):
        return self.device.type == "cuda"


class Timer:
    """CUDA-event or monotonic timer for one layer call. Elapsed values read once per step."""

    def __init__(self, ctx: EPContext):
        self.ctx = ctx
        self.marks = []

    def mark(self, name):
        if not self.ctx.profile:
            return
        if self.ctx.is_cuda():
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.marks.append((name, ev))
        else:
            self.marks.append((name, time.perf_counter()))

    def read(self):
        out = {}
        for (a, x), (b, y) in zip(self.marks, self.marks[1:]):
            out[b] = x.elapsed_time(y) if self.ctx.is_cuda() else (y - x) * 1e3
        return out


def _checksum(*ts):
    v = []
    for t in ts:
        f = t.detach().double().reshape(-1)
        w = torch.arange(f.numel(), device=f.device, dtype=torch.float64).remainder_(9973).add_(1)
        v += [f.sum(), (f * w).sum()]
    return torch.stack(v)


class EPMoE(nn.Module):
    def __init__(self, layer: int, ctx: EPContext, router_w: torch.Tensor, placement: Placement,
                 slot_w13: torch.Tensor, slot_w2: torch.Tensor, top_k: int, norm_topk: bool = True,
                 policy: str = "primary", info: str = "global", rounds: int = 8, sparse_threshold: int = 0):
        super().__init__()
        self.layer, self.ctx = layer, ctx
        self.router_w = router_w
        self.w13, self.w2 = slot_w13, slot_w2  # [S, 2I, H], [S, H, I]
        self.top_k, self.norm = top_k, norm_topk
        self.E, self.S = router_w.shape[0], slot_w13.shape[0]
        self.I = slot_w2.shape[2]
        self.policy_args = dict(policy=policy, info=info, rounds=rounds, sparse_threshold=sparse_threshold)
        self.set_placement(placement)
        self.stats = []  # per call: dict of device tensors / floats, drained by the engine
        self._prev_C = None
        self.count_acc = None  # optional [E] long tensor; per-expert demand seen by this rank

    # ------------------------------------------------------------------------------------------
    def set_placement(self, p: Placement):
        assert p.R == self.ctx.world and p.S == self.S
        self.placement = p
        self.slot_expert = torch.as_tensor(p.slots[self.ctx.rank], device=self.ctx.device)
        self.disp = TorchDispatcher(p, self.ctx.device, **self.policy_args)
        self._prev_C = None

    def set_policy(self, **kw):
        self.policy_args.update(kw)
        self.disp = TorchDispatcher(self.placement, self.ctx.device, **self.policy_args)
        self._prev_C = None

    # ------------------------------------------------------------------------------------------
    def route(self, x):
        logits = F.linear(x, self.router_w)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm:
            w = w / w.sum(dim=-1, keepdim=True)
        return w.to(logits.dtype), idx

    def _gather_counts(self, local):
        ctx = self.ctx
        if ctx.world == 1:
            return local[None]
        out = torch.empty(ctx.world, self.E, dtype=local.dtype, device=local.device)
        if dist.get_backend(ctx.group) == "nccl":
            dist.all_gather_into_tensor(out, local, group=ctx.group)
        else:
            lst = list(out.unbind(0))
            dist.all_gather(lst, local, group=ctx.group)
            out = torch.stack(lst)
        return out

    def forward(self, hidden):
        ctx = self.ctx
        shape = hidden.shape
        H = shape[-1]
        x_all = hidden.reshape(-1, H)
        mask = ctx.valid
        x = x_all[mask] if mask is not None else x_all
        T, k, R, S = x.shape[0], self.top_k, ctx.world, self.S
        tm = Timer(ctx)
        tm.mark("start")
        topw, topi = self.route(x)
        tm.mark("router")
        ids = topi.reshape(-1)
        if DEBUG_SYNC and R > 1:
            self._calls = getattr(self, "_calls", 0) + 1
            chk = torch.tensor([self.layer, ctx.step, self._calls], device=x.device, dtype=torch.long)
            lo, hi = chk.clone(), chk.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=ctx.group)
            dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=ctx.group)
            if not torch.equal(lo, hi):
                raise RuntimeError(f"collective misalignment rank={ctx.rank} layer/step/calls={chk.tolist()} min={lo.tolist()} max={hi.tolist()}")
        if self.count_acc is not None:
            self.count_acc += torch.bincount(ids, minlength=self.E)
        C = None
        if self.disp.needs_counts:
            local = torch.bincount(ids, minlength=self.E)
            if self.disp.info == "global":
                C = self._gather_counts(local)
            else:  # stale: use the previous step's global counts for this layer, gather current for next
                C = self._prev_C
                self._prev_C = self._gather_counts(local)
        tm.mark("info")
        tok_index = torch.arange(T, device=x.device).repeat_interleave(k)
        if self.disp.policy == "greedy" and not self.disp.no_replicas:
            dst, slot = self._greedy_exact_host(ids)
        else:
            dst, slot, _ = self.disp.choose(ids, ctx.rank, ctx.step, C, token_index=tok_index)
        tm.mark("decide")
        key = dst * S + slot
        order = torch.sort(key, stable=True).indices
        send_x = x[tok_index[order]]
        cnt_rs = torch.bincount(key, minlength=R * S).view(R, S)
        tm.mark("pack")
        if R > 1:
            recv_rs = torch.empty_like(cnt_rs)
            dist.all_to_all_single(recv_rs, cnt_rs, group=ctx.group)
        else:
            recv_rs = cnt_rs
        host = torch.cat([cnt_rs.sum(1), recv_rs.sum(1), recv_rs.sum(0)]).tolist()  # the one sync
        send_split, recv_split, slot_counts = host[:R], host[R:2 * R], host[2 * R:]
        tm.mark("a2a_counts")
        n_recv = sum(recv_split)
        if R > 1:
            recv_x = x.new_empty((n_recv, H))
            dist.all_to_all_single(recv_x, send_x, recv_split, send_split, group=ctx.group)
        else:
            recv_x = send_x
        tm.mark("a2a_dispatch")
        slot_of = torch.arange(S, device=x.device).repeat(R).repeat_interleave(recv_rs.reshape(-1), output_size=n_recv)
        perm = torch.sort(slot_of, stable=True).indices
        xs = recv_x[perm]
        ys = torch.empty_like(xs)
        off = 0
        for j, c in enumerate(slot_counts):
            if c:
                seg = xs[off:off + c]
                gu = F.linear(seg, self.w13[j])
                ys[off:off + c] = F.linear(F.silu(gu[:, :self.I]) * gu[:, self.I:], self.w2[j])
                off += c
        y_recv = torch.empty_like(ys)
        y_recv[perm] = ys
        tm.mark("compute")
        if R > 1:
            back = x.new_empty((T * k, H))
            dist.all_to_all_single(back, y_recv, send_split, recv_split, group=ctx.group)
        else:
            back = y_recv
        tm.mark("a2a_combine")
        y = torch.empty_like(back)
        y[order] = back
        out = (topw.float().unsqueeze(-1) * y.view(T, k, H).float()).sum(1).to(x.dtype)
        tm.mark("combine")
        if mask is not None:
            full = torch.zeros_like(x_all)
            full[mask] = out
            out = full
        st = dict(layer=self.layer, step=ctx.step, tokens=T, recv=n_recv, sent_remote=T * k - send_split[ctx.rank],
                  recv_remote=n_recv - recv_split[ctx.rank], slot_counts=slot_counts, timer=tm)
        if ctx.record_routes:
            st["topk"] = topi.detach().to("cpu", non_blocking=True)
            st["dst"] = dst.detach().view(T, k).to("cpu", non_blocking=True)
        self.stats.append(st)
        return out.view(shape)

    def _greedy_exact_host(self, ids):
        """Exact sequential greedy over the whole step: gather every rank's ids, run the CPU
        reference, keep this rank's part. Deliberately pays the real host round trip."""
        from .dispatch import dispatch_np
        ctx = self.ctx
        n = torch.tensor([ids.numel()], device=ids.device)
        sizes = [torch.zeros_like(n) for _ in range(ctx.world)]
        dist.all_gather(sizes, n, group=ctx.group) if ctx.world > 1 else sizes.__setitem__(0, n)
        sizes = [int(s.item()) for s in sizes]
        M = max(max(sizes), 1)
        pad = torch.full((M,), -1, dtype=torch.long, device=ids.device)
        pad[:ids.numel()] = ids
        allp = [torch.empty_like(pad) for _ in range(ctx.world)]
        dist.all_gather(allp, pad, group=ctx.group) if ctx.world > 1 else allp.__setitem__(0, pad)
        host = torch.stack(allp).cpu().numpy()
        flat = np.concatenate([host[r, :sizes[r]] for r in range(ctx.world)])
        src = np.concatenate([np.full(sizes[r], r) for r in range(ctx.world)])
        idx = dispatch_np("greedy", flat[:, None], src, self.placement, step=ctx.step)[:, 0]
        off = sum(sizes[:ctx.rank])
        mine = torch.as_tensor(idx[off:off + sizes[ctx.rank]], device=ids.device)
        return self.disp.rr[ids, mine], self.disp.rs[ids, mine]

    # ------------------------------------------------------------------------------------------
    # Two-phase migration
    def stage(self, new: Placement):
        """Collective over the group. Returns a staged object or None after a coordinated rollback."""
        ctx = self.ctx
        old = self.placement
        moves = slot_moves(old, new)
        t0 = time.perf_counter()
        if ctx.is_cuda():
            torch.cuda.synchronize()
            base_mem = torch.cuda.memory_allocated()
        staged, ops, sums_in, sums_out = {}, [], {}, []
        local_slot = {int(e): j for j, e in enumerate(old.slots[ctx.rank]) if e >= 0}
        nbytes = 0
        ok = True
        try:
            for (r, j, e, src) in moves:
                if r == ctx.rank and src == ctx.rank:
                    js = local_slot[e]
                    staged[j] = (self.w13[js].clone(), self.w2[js].clone(), None)
                elif r == ctx.rank:
                    b13, b2 = torch.empty_like(self.w13[0]), torch.empty_like(self.w2[0])
                    cs = torch.empty(4, dtype=torch.float64, device=ctx.device)
                    ops += [dist.P2POp(dist.irecv, b13, src, ctx.group), dist.P2POp(dist.irecv, b2, src, ctx.group),
                            dist.P2POp(dist.irecv, cs, src, ctx.group)]
                    staged[j] = (b13, b2, cs)
                    nbytes += b13.numel() * b13.element_size() + b2.numel() * b2.element_size()
                elif src == ctx.rank:
                    js = local_slot[e]
                    cs = _checksum(self.w13[js], self.w2[js])
                    sums_out.append(cs)
                    ops += [dist.P2POp(dist.isend, self.w13[js], r, ctx.group), dist.P2POp(dist.isend, self.w2[js], r, ctx.group),
                            dist.P2POp(dist.isend, cs, r, ctx.group)]
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
            for j, (b13, b2, cs) in staged.items():
                if cs is not None and not torch.allclose(_checksum(b13, b2), cs, rtol=0, atol=0):
                    ok = False
            if ctx.fail_next_stage:
                ok, ctx.fail_next_stage = False, False
        except RuntimeError:
            ok = False
        peak = 0
        if ctx.is_cuda():
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - base_mem
        flag = torch.tensor([1 if ok else 0], device=ctx.device)
        if ctx.world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=ctx.group)
        info = dict(layer=self.layer, copies=sum(1 for m in moves if m[3] != m[0]), local_copies=sum(1 for m in moves if m[3] == m[0]),
                    bytes_in=nbytes, stage_ms=(time.perf_counter() - t0) * 1e3, transient_bytes=peak, ok=bool(flag.item()))
        if not flag.item():
            staged.clear()  # rollback: discard buffers, keep old map and weights
            return None, info
        return (new, staged), info

    def commit(self, staged):
        new, buf = staged
        for j, (b13, b2, _) in buf.items():
            self.w13[j].copy_(b13)
            self.w2[j].copy_(b2)
        self.set_placement(new)

    def verify_slots(self, expert_sums: dict):
        """Check local slot weights against reference checksums {expert: tensor} (tests/audits)."""
        for j, e in enumerate(self.placement.slots[self.ctx.rank]):
            if e >= 0 and e in expert_sums:
                if not torch.allclose(_checksum(self.w13[j], self.w2[j]), expert_sums[e].to(self.w13.device)):
                    return False
        return True


def read_stats(layers, reset=True):
    """Drain per-call stats from EPMoE layers into plain Python records (forces one sync)."""
    if layers and layers[0].ctx.is_cuda():
        torch.cuda.synchronize()
    out = []
    for m in layers:
        for st in m.stats:
            rec = {k: v for k, v in st.items() if k not in ("timer", "topk", "dst")}
            rec["ms"] = st["timer"].read()
            if "topk" in st:
                rec["topk"], rec["dst"] = st["topk"].numpy(), st["dst"].numpy()
            out.append(rec)
        if reset:
            m.stats.clear()
    return out
