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
    # V2 profiling (opt-in; all off by default and when EF_PROFILE is unset)
    profile_detail: bool = field(default_factory=lambda: os.environ.get("EF_PROFILE", "0") in ("1", "2"))
    nvtx: bool = field(default_factory=lambda: os.environ.get("EF_PROFILE", "0") == "2" or os.environ.get("EF_NVTX") == "1")
    profile_kernels: bool = False  # torch.profiler record_function ranges per phase (profile_run only)
    phase_sink: list | None = None  # read_stats appends detailed per-call records here when set
    sync_count: int = 0  # explicit host-device syncs issued by EP layers while detail profiling is on
    v2state: object = None  # shared V2 dispatch state (expertflow.v2.state.V2State)
    # opt-in fixed-capacity execution (expertflow.fixedcap); unused by the default path
    fixedcap: bool = False  # some layer runs exec="fixedcap": serving loops then agree on fc_rows per step
    fc_rows: int | None = None  # global max rows per rank this step, identical on every rank (set by the loop)
    fc_step: torch.Tensor | None = None  # device step counter for CUDA graph replay (else ctx.step is used)

    def is_cuda(self):
        return self.device.type == "cuda"


class Timer:
    """CUDA-event or monotonic timer for one layer call. Elapsed values read once per step.

    Each mark ends the interval named after it. With ``ctx.profile`` the V1 marks are recorded exactly
    as before. With ``ctx.profile_detail`` (env EF_PROFILE=1) finer sub-phase boundaries are recorded
    too, together with host wall-clock times; ``read`` still returns the V1 phase totals (sub-phases
    are summed into their V1 phase) and ``read_detail`` returns the fine breakdown. With ``ctx.nvtx``
    (EF_PROFILE=2 or EF_NVTX=1) each boundary also emits an NVTX mark and the layer call an NVTX range.
    When profiling is off every call returns immediately: no events, no syncs.
    """

    def __init__(self, ctx: EPContext, layer: int = -1):
        self.ctx = ctx
        self.on = bool(ctx.profile) or ctx.profile_detail
        self.detail = ctx.profile_detail
        self.layer = layer
        self.marks = []
        self._rf = None

    def mark(self, name, detail=None):
        if not self.on:
            return
        self._rec(name, detail or name)

    def sub(self, dname, v1name):
        """Detail-only boundary inside V1 phase ``v1name`` (ends sub-interval ``dname``)."""
        if not self.detail:
            return
        self._rec(v1name, dname)

    def _rec(self, v1, d):
        ctx = self.ctx
        if ctx.is_cuda():
            t = torch.cuda.Event(enable_timing=True)
            t.record()
        else:
            t = time.perf_counter()
        self.marks.append((v1, d, t, time.perf_counter() if self.detail else None))
        if ctx.nvtx and ctx.is_cuda():
            if len(self.marks) == 1:
                torch.cuda.nvtx.range_push(f"ef:L{self.layer}")
            torch.cuda.nvtx.mark(f"ef:L{self.layer}:{d}")
            if v1 == "combine":
                torch.cuda.nvtx.range_pop()
        if ctx.profile_kernels:
            if self._rf is not None:
                self._rf.__exit__(None, None, None)
                self._rf = None
            if v1 != "combine":
                self._rf = torch.autograd.profiler.record_function(f"ef:after:{d}")
                self._rf.__enter__()

    def _intervals(self, host=False):
        out = []
        cuda = self.ctx.is_cuda()
        for (_, _, x, hx), (b1, bd, y, hy) in zip(self.marks, self.marks[1:]):
            if host:
                ms = (hy - hx) * 1e3 if (hx is not None and hy is not None) else float("nan")
            else:
                ms = x.elapsed_time(y) if cuda else (y - x) * 1e3
            out.append((b1, bd, ms))
        return out

    def read(self):
        out = {}
        for b, _, ms in self._intervals():
            out[b] = out.get(b, 0.0) + ms
        return out

    def read_detail(self):
        """{'gpu': {phase: ms}, 'host': {phase: ms}, 'seq': [phase names in order]} (detail mode)."""
        g, h, seq = {}, {}, []
        for (b, d, ms), (_, _, hms) in zip(self._intervals(), self._intervals(host=True)):
            g[d] = g.get(d, 0.0) + ms
            h[d] = h.get(d, 0.0) + hms
            seq.append(d)
        return dict(gpu=g, host=h, seq=seq)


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
                 policy: str = "primary", info: str = "global", rounds: int = 8, sparse_threshold: int = 0, v2=None,
                 exec: str = "ep", fixedcap=None):
        super().__init__()
        self.layer, self.ctx = layer, ctx
        self.router_w = router_w
        self.w13, self.w2 = slot_w13, slot_w2  # [S, 2I, H], [S, H, I]
        self.top_k, self.norm = top_k, norm_topk
        self.E, self.S = router_w.shape[0], slot_w13.shape[0]
        self.I = slot_w2.shape[2]
        self.policy_args = dict(policy=policy, info=info, rounds=rounds, sparse_threshold=sparse_threshold)
        self.v2 = None  # V2Config when an opt-in V2 policy is active (policy="v2")
        self._fd = None  # cached FusedDispatch for the current placement (V2 only)
        self.fc = None  # FixedCapConfig when exec="fixedcap" (opt-in, expertflow.fixedcap)
        self.fc_fallbacks = 0  # fixedcap calls served by the existing path (agreed rows > max_tokens)
        self._fc_version = None
        self._set_v2(v2)
        self._set_exec(exec, fixedcap)
        self.set_placement(placement)
        self.stats = []  # per call: dict of device tensors / floats, drained by the engine
        self._prev_C = None
        self.count_acc = None  # optional [E] long tensor; per-expert demand seen by this rank

    # ------------------------------------------------------------------------------------------
    def set_placement(self, p: Placement):
        assert p.R == self.ctx.world and p.S == self.S
        self.placement = p
        self.slot_expert = torch.as_tensor(p.slots[self.ctx.rank], device=self.ctx.device)
        self.disp = self._make_disp(p)
        self._prev_C = None
        self._fd = None
        self._fc_version = p.version
        self.__dict__.pop("_fc_w2cat", None)  # fixedcap fold weight copy: stale after a migration commit
        if self.__dict__.get("_fc_graphs"):  # fixedcap CUDA graphs captured the old chooser tables
            torch.cuda.synchronize()  # no replay may still be running when their memory is released
            self.__dict__.pop("_fc_graphs")
        if self.v2 is not None and self.ctx.v2state is not None:
            self.ctx.v2state.invalidate()

    def _make_disp(self, p):
        if self.policy_args.get("policy") in ("lookup", "whole_uniform"):
            from .fixedcap import make_dispatcher  # count-free choosers from the V3 replay study
            return make_dispatcher(p, self.ctx.device, self.ctx.rank, phases=self.fc.phases if self.fc else 8,
                                   **self.policy_args)
        return TorchDispatcher(p, self.ctx.device, **self.policy_args)

    def set_policy(self, **kw):
        v2 = kw.pop("v2", None)
        has_exec = "exec" in kw or "fixedcap" in kw
        ex, fc = kw.pop("exec", "ep"), kw.pop("fixedcap", None)
        if has_exec or self.fc is not None:  # validate before changing any state
            from .fixedcap import FixedCapConfig, check_policy
            check_policy(ex if has_exec else "fixedcap", kw.get("policy", self.policy_args.get("policy", "primary")))
            if has_exec and ex == "fixedcap":
                FixedCapConfig.from_dict(fc)
        self.policy_args.update(kw)
        self._set_v2(v2)
        if has_exec or self.fc is not None:  # a call without exec keys keeps fixedcap only if still valid
            self._set_exec(ex if has_exec else "fixedcap", fc if has_exec else self.fc)
        self.disp = self._make_disp(self.placement)
        self._prev_C = None

    def _set_exec(self, exec_="ep", fixedcap=None):
        """Opt-in fixed-capacity execution (``exec="fixedcap"``); ``"ep"`` is the existing path."""
        from .fixedcap import FixedCapConfig, check_policy
        check_policy(exec_, self.policy_args.get("policy", "primary"))
        self.fc = FixedCapConfig.from_dict(fixedcap) if exec_ == "fixedcap" else None
        self.ctx.fixedcap = self.fc is not None

    def _set_v2(self, v2):
        """Opt-in V2 dispatch. ``policy='v2'`` requires a config; any V1 policy name clears it."""
        if self.policy_args.get("policy") != "v2":
            self.v2 = None
            return
        from .v2.core import V2Config
        from .v2.state import attach
        self.v2 = V2Config.from_dict(v2 if v2 is not None else {})
        self._fd = None
        attach(self.ctx, self)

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
        if self.fc is not None:
            from .fixedcap import forward as fixedcap_forward
            out = fixedcap_forward(self, hidden)
            if out is not None:
                return out
            # agreed rows exceed fixedcap.max_tokens on every rank: existing path, same replica chooser
        if self.v2 is not None:
            return self._forward_v2(hidden)
        ctx = self.ctx
        shape = hidden.shape
        H = shape[-1]
        x_all = hidden.reshape(-1, H)
        mask = ctx.valid
        x = x_all[mask] if mask is not None else x_all
        T, k, R, S = x.shape[0], self.top_k, ctx.world, self.S
        tm = Timer(ctx, self.layer)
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
            tm.sub("count", "info")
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
        tm.sub("a2a_counts", "a2a_counts")
        host = torch.cat([cnt_rs.sum(1), recv_rs.sum(1), recv_rs.sum(0)]).tolist()  # the one sync
        if ctx.profile_detail:
            ctx.sync_count += 1
        send_split, recv_split, slot_counts = host[:R], host[R:2 * R], host[2 * R:]
        tm.mark("a2a_counts", detail="host_sync")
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
        tm.sub("recv_perm", "compute")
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

    # ------------------------------------------------------------------------------------------
    # V2 forward (opt-in, policy="v2"): fused decision + counting-sort pack, optional piggybacked
    # counts on the existing count all_to_all, optional batched expert compute. Same single host
    # sync per layer as V1; the only extra collective is the all_gather of fresh global counts in
    # modes that ask for it (waterfill/global, adaptive when its gate opens).
    def _fused(self):
        if self._fd is None:
            from .kernels import FusedDispatch
            self._fd = FusedDispatch(self.placement, self.ctx.device, backend=self.v2.backend)
        return self._fd

    def _forward_v2(self, hidden):
        ctx, cfg = self.ctx, self.v2
        shape = hidden.shape
        H = shape[-1]
        x_all = hidden.reshape(-1, H)
        mask = ctx.valid
        x = x_all[mask] if mask is not None else x_all
        T, k, R, S, E = x.shape[0], self.top_k, ctx.world, self.S, self.E
        state = ctx.v2state
        fd = self._fused()
        mode = state.begin_layer(self)  # host-side, identical on every rank
        tm = Timer(ctx, self.layer)
        tm.mark("start")
        topw, topi = self.route(x)
        tm.mark("router")
        ids = topi.reshape(-1)
        if self.count_acc is not None:
            self.count_acc += torch.bincount(ids, minlength=E)
        local = torch.bincount(ids, minlength=E)
        tm.sub("count", "info")
        ctot = offs = None
        if mode == "fresh":
            C = self._gather_counts(local)
            ctot = C.sum(0)
            offs = (C.cumsum(0) - C)[ctx.rank]
        tm.mark("info", detail="gather")
        piggy = cfg.piggyback
        if mode in ("fresh", "local"):
            cumA, pay, start = fd.plan("alloc", local, ctot=ctot, offs=offs, rounds=cfg.rounds, piggy=piggy)
        elif mode == "table":
            kind, tab = state.table(self)
            cumA, pay, start = fd.plan(kind, local, table=tab, piggy=piggy)
        else:
            cumA, pay, start = fd.plan("primary", local, piggy=piggy)
        tm.sub("plan", "decide")
        send_pos, src_tok, dst = fd.assign(ids, offs, cumA, start, k)
        tm.mark("decide", detail="assign")
        send_x = x[src_tok]
        tm.mark("pack")
        if R > 1:
            recv_pay = torch.empty_like(pay)
            dist.all_to_all_single(recv_pay, pay, group=ctx.group)
        else:
            recv_pay = pay
        tm.sub("a2a_counts", "a2a_counts")
        cnt_rs, recv_rs = pay[:, :S], recv_pay[:, :S]
        parts = [cnt_rs.sum(1), recv_rs.sum(1), recv_rs.sum(0)]
        if piggy:
            parts.append(recv_pay[:, S:].reshape(-1))
        host = torch.cat(parts).cpu().numpy()  # the one sync
        if ctx.profile_detail:
            ctx.sync_count += 1
        send_split, recv_split = host[:R].tolist(), host[R:2 * R].tolist()
        slot_counts = host[2 * R:2 * R + S].tolist()
        if piggy:
            state.observe(self, host[2 * R + S:].reshape(R, E))
        tm.mark("a2a_counts", detail="host_sync")
        n_recv = sum(recv_split)
        if R > 1:
            recv_x = x.new_empty((n_recv, H))
            dist.all_to_all_single(recv_x, send_x, recv_split, send_split, group=ctx.group)
        else:
            recv_x = send_x
        tm.mark("a2a_dispatch")
        slot_sorted, perm = torch.sort(torch.arange(S, device=x.device).repeat(R).repeat_interleave(
            recv_rs.reshape(-1), output_size=n_recv), stable=True)
        xs = recv_x[perm]
        tm.sub("recv_perm", "compute")
        ys, how = self._expert_compute(xs, slot_counts, slot_sorted, recv_rs)
        y_recv = torch.empty_like(ys)
        y_recv[perm] = ys
        tm.mark("compute")
        if R > 1:
            back = x.new_empty((T * k, H))
            dist.all_to_all_single(back, y_recv, send_split, recv_split, group=ctx.group)
        else:
            back = y_recv
        tm.mark("a2a_combine")
        y = back[send_pos]
        out = (topw.float().unsqueeze(-1) * y.view(T, k, H).float()).sum(1).to(x.dtype)
        tm.mark("combine")
        if mask is not None:
            full = torch.zeros_like(x_all)
            full[mask] = out
            out = full
        st = dict(layer=self.layer, step=ctx.step, tokens=T, recv=n_recv, sent_remote=T * k - send_split[ctx.rank],
                  recv_remote=n_recv - recv_split[ctx.rank], slot_counts=slot_counts, timer=tm,
                  v2_mode=mode, v2_compute=how, active_slots=sum(1 for c in slot_counts if c))
        if state.last_refresh_ms is not None:
            st["v2_refresh_ms"], state.last_refresh_ms = state.last_refresh_ms, None
        if ctx.record_routes:
            st["topk"] = topi.detach().to("cpu", non_blocking=True)
            st["dst"] = dst.detach().view(T, k).to("cpu", non_blocking=True)
        self.stats.append(st)
        return out.view(shape)

    def _expert_compute(self, xs, slot_counts, slot_sorted, recv_rs):
        """Expert FFN over slot-sorted rows. 'loop' is the V1 per-slot loop; 'bmm' pads every slot to
        the largest count and runs two batched GEMMs (fewer launches, padded FLOPs, reads every slot's
        weights); 'grouped' uses torch._grouped_mm when available; 'auto' picks bmm when padding
        waste is bounded by ``bmm_waste``."""
        cfg = self.v2
        how = cfg.compute
        n = xs.shape[0]
        S, I = self.S, self.I
        maxc = max(slot_counts) if slot_counts else 0
        if how == "auto":
            how = "bmm" if n and maxc * S <= cfg.bmm_waste * n else "loop"
        if how == "grouped" and n:
            gm = getattr(torch, "_grouped_mm", None)
            if gm is not None and getattr(self, "_grouped_ok", True):
                try:
                    offs = recv_rs.sum(0).cumsum(0).to(torch.int32)
                    gu = gm(xs, self.w13.transpose(1, 2), offs=offs)
                    ys = gm(F.silu(gu[:, :I]) * gu[:, I:], self.w2.transpose(1, 2), offs=offs)
                    return ys, "grouped"
                except (RuntimeError, TypeError, NotImplementedError):
                    self._grouped_ok = False
            how = "loop"
        if how == "bmm" and n:
            tot = recv_rs.sum(0)
            sstart = tot.cumsum(0) - tot
            dpos = slot_sorted * maxc + torch.arange(n, device=xs.device) - sstart[slot_sorted]
            xp = xs.new_zeros((S * maxc, xs.shape[1])).index_copy_(0, dpos, xs).view(S, maxc, -1)
            gu = torch.bmm(xp, self.w13.transpose(1, 2))
            yp = torch.bmm(F.silu(gu[..., :I]) * gu[..., I:], self.w2.transpose(1, 2))
            return yp.reshape(S * maxc, -1)[dpos], "bmm"
        ys = torch.empty_like(xs)
        off = 0
        for j, c in enumerate(slot_counts):
            if c:
                seg = xs[off:off + c]
                gu = F.linear(seg, self.w13[j])
                ys[off:off + c] = F.linear(F.silu(gu[:, :I]) * gu[:, I:], self.w2[j])
                off += c
        return ys, "loop"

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
    sink = layers[0].ctx.phase_sink if layers else None
    for m in layers:
        for st in m.stats:
            rec = {k: (v.ef_value() if hasattr(v, "ef_value") else v) for k, v in st.items() if k not in ("timer", "topk", "dst")}
            rec["ms"] = st["timer"].read()
            if st["timer"].detail:
                rec["ms_detail"] = st["timer"].read_detail()
            if "topk" in st:
                rec["topk"], rec["dst"] = st["topk"].numpy(), st["dst"].numpy()
            if sink is not None:
                sink.append({k: v for k, v in rec.items() if k not in ("topk", "dst")})
            out.append(rec)
        if reset:
            m.stats.clear()
    return out
