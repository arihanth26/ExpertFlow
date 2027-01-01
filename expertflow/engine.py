"""Lockstep data-parallel-attention / expert-parallel serving loop with per-token timing.

Scheduling (identical for every policy): requests are assigned to ranks by arrival order
(request i -> rank i mod R); a rank admits up to ``max_batch`` arrived requests whenever its
previous batch has drained (static batching). Every step all ranks run one forward pass (or an
empty MoE pass when idle) so collectives stay matched. Output lengths are fixed per request so
that work is identical across policies; generation is greedy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributed as dist

from .ep import EPContext, read_stats


@dataclass
class Request:
    rid: str
    cls: str
    arrival: float  # seconds after run start (scheduled)
    prompt_ids: list
    out_len: int
    rank: int = 0


@dataclass
class ReqResult:
    rid: str
    cls: str
    rank: int
    arrival: float
    admitted: float = np.nan
    token_times: list = field(default_factory=list)
    tokens: list = field(default_factory=list)
    n_prompt: int = 0


class Engine:
    def __init__(self, model, moe: dict, ctx: EPContext, config, max_batch=16, controller=None, pad_id=0):
        self.model, self.moe, self.ctx, self.config = model, moe, ctx, config
        self.layers = [moe[k] for k in sorted(moe)]
        self.max_batch = max_batch
        self.controller = controller
        self.pad_id = pad_id
        self.H = config.hidden_size
        self.dtype = next(model.parameters()).dtype

    # ------------------------------------------------------------------------------------------
    def _collective_state(self, has_batch: bool, next_arrival: float, want_stop: bool, rows=None):
        if rows is not None:  # opt-in fixedcap: the same all-reduce also agrees on the step's max rows per rank
            t = torch.tensor([float(has_batch), -next_arrival, float(want_stop), float(rows)], device=self.ctx.device,
                             dtype=torch.float64)
            if self.ctx.world > 1:
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
            h = t.tolist()
            self.ctx.fc_rows = int(h[3])
            return bool(h[0]), -float(h[1]), bool(h[2])
        t = torch.tensor([float(has_batch), -next_arrival, float(want_stop)], device=self.ctx.device, dtype=torch.float64)
        if self.ctx.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t[0].item()), -float(t[1].item()), bool(t[2].item())

    @staticmethod
    def _step_rows(batch) -> int:
        """Rows this rank's MoE layers see in the coming forward pass (fixedcap capacity agreement)."""
        if batch is None:
            return 0
        if "pending" in batch:
            reqs = batch["pending"]
            return len(reqs) * max(len(r.prompt_ids) for r in reqs)
        return len(batch["reqs"])

    def _idle_step(self):
        empty = torch.empty(0, self.H, device=self.ctx.device, dtype=self.dtype)
        self.ctx.valid = None
        for m in self.layers:
            m(empty)

    @torch.no_grad()
    def _prefill(self, reqs):
        from transformers import DynamicCache
        dev = self.ctx.device
        L = max(len(r.prompt_ids) for r in reqs)
        ids = torch.full((len(reqs), L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(reqs), L), dtype=torch.long)
        for i, r in enumerate(reqs):
            n = len(r.prompt_ids)
            ids[i, L - n:] = torch.as_tensor(r.prompt_ids)
            mask[i, L - n:] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        cache = DynamicCache(config=self.config)
        self.ctx.valid = mask.reshape(-1).bool()
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1)
        self.ctx.valid = None
        nxt = out.logits[:, -1].float().argmax(-1)
        return dict(cache=cache, mask=mask, pos=pos[:, -1], next=nxt, reqs=list(reqs))

    @torch.no_grad()
    def _decode(self, b):
        b["mask"] = torch.cat([b["mask"], torch.ones_like(b["mask"][:, :1])], 1)
        b["pos"] = b["pos"] + 1
        self.ctx.valid = None
        out = self.model(input_ids=b["next"][:, None], attention_mask=b["mask"], position_ids=b["pos"][:, None],
                         cache=b["cache"], use_cache=True)
        b["next"] = out.logits[:, -1].float().argmax(-1)

    # ------------------------------------------------------------------------------------------
    def run(self, requests, deadline: float | None = None, drain_every=64, record_routes=False, stop_fn=None):
        """Serve ``requests`` (global list). Returns this rank's results dict.

        deadline: monotonic time after which ranks stop admitting and finish early (partial run).
        """
        ctx = self.ctx
        R = ctx.world
        mine = sorted([r for r in requests if r.rank == ctx.rank], key=lambda r: (r.arrival, r.rid))
        res = {r.rid: ReqResult(r.rid, r.cls, ctx.rank, r.arrival, n_prompt=len(r.prompt_ids)) for r in mine}
        steps = []
        layer_rows = []
        ctx.record_routes = record_routes
        routes = []
        if ctx.is_cuda():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        if R > 1:
            dist.barrier()
        t0 = time.monotonic()
        ptr, batch, step = 0, None, 0
        truncated = False
        while True:
            now = time.monotonic() - t0
            stop_local = (deadline is not None and time.monotonic() > deadline) or (stop_fn is not None and stop_fn())
            if batch is None and ptr < len(mine) and not stop_local and not truncated:
                adm = []
                while ptr < len(mine) and mine[ptr].arrival <= now and len(adm) < self.max_batch:
                    adm.append(mine[ptr])
                    ptr += 1
                if adm:
                    batch = dict(pending=adm)
            nxt_arr = mine[ptr].arrival if ptr < len(mine) and not (stop_local or truncated) else np.inf
            rows = self._step_rows(batch) if ctx.fixedcap else None
            any_batch, next_arrival, any_stop = self._collective_state(batch is not None, nxt_arr if batch is None else now, stop_local,
                                                                       rows)
            if any_stop and not truncated:
                truncated = True
            if not any_batch:
                if not np.isfinite(next_arrival) or truncated:
                    break
                wait = next_arrival - (time.monotonic() - t0)
                if wait > 0:
                    time.sleep(wait)
                continue
            ts = time.monotonic()
            phase = "idle"
            ntok = 0
            if batch is None:
                self._idle_step()
            elif "pending" in batch:
                reqs = batch["pending"]
                tadm = time.monotonic() - t0
                for r in reqs:
                    res[r.rid].admitted = tadm
                batch = self._prefill(reqs)
                phase = "prefill"
                ntok = int(sum(len(r.prompt_ids) for r in reqs))
            else:
                self._decode(batch)
                phase = "decode"
                ntok = len(batch["reqs"])
            if batch is not None and "next" in batch:
                toks = batch["next"].tolist()  # D2H copy, as a streaming server would do
                tnow = time.monotonic() - t0
                keep = []
                for i, (r, tok) in enumerate(zip(batch["reqs"], toks)):
                    rr = res[r.rid]
                    rr.tokens.append(tok)
                    rr.token_times.append(tnow)
                    if len(rr.tokens) < r.out_len:
                        keep.append(i)
                if len(keep) == 0:
                    batch = None
                elif len(keep) < len(batch["reqs"]):
                    ki = torch.as_tensor(keep, device=ctx.device)
                    batch["cache"].batch_select_indices(ki)
                    batch["mask"], batch["pos"], batch["next"] = batch["mask"][ki], batch["pos"][ki], batch["next"][ki]
                    batch["reqs"] = [batch["reqs"][i] for i in keep]
            te = time.monotonic()
            steps.append((step, ts - t0, (te - ts) * 1e3, phase, ntok))
            step += 1
            ctx.step = step
            if self.controller is not None:
                self.controller.after_step(step)
            if step % drain_every == 0:
                layer_rows += self._drain(routes, record_routes)
        layer_rows += self._drain(routes, record_routes)
        ctx.fc_rows = None
        elapsed = time.monotonic() - t0
        peak = torch.cuda.max_memory_allocated() if ctx.is_cuda() else 0
        ctx.record_routes = False
        return dict(rank=ctx.rank, elapsed_s=elapsed, steps=steps, layers=layer_rows, truncated=truncated,
                    requests=[vars(r) for r in res.values()], peak_mem_bytes=peak, routes=routes)

    def _drain(self, routes, record):
        rows = []
        for st in read_stats(self.layers):
            ms = st.get("ms", {})
            rows.append((st["step"], st["layer"], st["tokens"], st["recv"], st["sent_remote"], st["recv_remote"],
                         *(ms.get(p, np.nan) for p in ("router", "info", "decide", "pack", "a2a_counts", "a2a_dispatch", "compute", "a2a_combine", "combine"))))
            if record and "topk" in st:
                routes.append(dict(step=st["step"], layer=st["layer"], topk=st["topk"], dst=st["dst"]))
        return rows


LAYER_COLS = ("step", "layer", "tokens", "recv", "sent_remote", "recv_remote", "ms_router", "ms_info", "ms_decide", "ms_pack",
              "ms_a2a_counts", "ms_a2a_dispatch", "ms_compute", "ms_a2a_combine", "ms_combine")
