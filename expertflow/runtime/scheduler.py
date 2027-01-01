"""Continuous-batching scheduler.

Rank 0 runs a ``Frontend``: a background thread that owns the request queue, assigns requests to ranks,
broadcasts one command per step, runs its own share of the step and gathers token events from every rank.
Ranks other than 0 run ``worker_loop``, which follows the commands. With one process no collectives are used.

Admission is dynamic: between any two steps, waiting requests are assigned to the least loaded rank that has
fewer than ``max_batch_size`` sequences (FIFO order). Finished and cancelled sequences leave the batch
immediately, which frees their slot for the next step.

Control messages go over a CPU (gloo) process group so they never synchronize GPU streams; the MoE all-to-all
traffic uses the default group.
"""
from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional, cast

import torch

from ..api_types import EngineStats, ExpertFlowError, GenerationConfig, Response, TokenEvent, Usage
from .batch import LocalBatch

log = logging.getLogger("expertflow.runtime")


# ---------------------------------------------------------------------------------------------- one step

def step_local(batch: LocalBatch, cmd: dict, rank: int, world: int, ctrl_group=None) -> tuple:
    """Run one scheduler step on this rank. Returns (events, moe_loads per forward pass, traffic counters)."""
    if cmd.get("set_policy"):
        batch.set_policy(**cmd["set_policy"])
    ev = batch.cancel(cmd.get("cancel", ()))
    batch.admit(cmd.get("admit", {}).get(rank, ()))
    has_dec, has_pre = bool(batch.active), bool(batch.pending)
    fc = bool(getattr(batch.ctx, "fixedcap", False))  # opt-in fixedcap: also agree on rows per forward pass
    rows = [len(batch.active), len(batch.pending) * max((len(s.prompt) for s in batch.pending), default=0)] if fc else []
    if world > 1:
        import torch.distributed as dist
        f = torch.tensor([int(has_dec), int(has_pre)] + rows, dtype=torch.long)
        dist.all_reduce(f, op=dist.ReduceOp.MAX, group=ctrl_group)
        any_dec, any_pre = bool(f[0]), bool(f[1])
        if fc:
            rows = [int(f[2]), int(f[3])]
    else:
        any_dec, any_pre = has_dec, has_pre
    loads = []
    try:
        if any_dec:
            if fc:
                batch.ctx.fc_rows = rows[0]
            if has_dec:
                e, l = batch.decode()
                ev += e
            else:
                l = batch.idle_pass()
            loads.append(l)
        if any_pre:
            if fc:
                batch.ctx.fc_rows = rows[1]
            if has_pre:
                e, l = batch.prefill()
                ev += e
            else:
                l = batch.idle_pass()
            loads.append(l)
    finally:
        if fc:
            batch.ctx.fc_rows = None
    return ev, loads, batch.take_traffic()


def worker_loop(batch: LocalBatch, rank: int, world: int, ctrl_group, device=None) -> None:
    """Follow rank 0's commands until it sends shutdown. Runs on every rank except 0."""
    import torch.distributed as dist
    if device is not None and device.type == "cuda":
        torch.cuda.set_device(device)
    while True:
        box = [None]
        dist.broadcast_object_list(box, src=0, group=ctrl_group)
        cmd = box[0]
        if cmd is None or cmd.get("op") == "shutdown":
            log.debug("rank %d: shutdown", rank)
            return
        out = step_local(batch, cmd, rank, world, ctrl_group)
        nothing: Optional[list[Any]] = None
        dist.gather_object(out, nothing, dst=0, group=ctrl_group)


# ---------------------------------------------------------------------------------------------- rank 0

_DONE = object()


@dataclass
class RequestState:
    rid: str
    prompt_len: int
    gen: GenerationConfig
    t_submit: float
    q: "queue.Queue" = field(default_factory=queue.Queue)
    rank: Optional[int] = None
    tokens: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    t_done: Optional[float] = None
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    done: threading.Event = field(default_factory=threading.Event)

    def response(self) -> Response:
        return Response(request_id=self.rid, text="".join(self.parts), token_ids=list(self.tokens),
                        finish_reason=cast(Any, self.finish_reason or "error"), usage=Usage(self.prompt_len, len(self.tokens)),
                        ttft_s=None if self.t_first is None else self.t_first - self.t_submit,
                        latency_s=None if self.t_done is None else self.t_done - self.t_submit)


class Frontend:
    def __init__(self, batch: LocalBatch, world: int, max_batch_size: int, ctrl_group=None, device=None,
                 dispatch: str = "primary", placement: str = "uniform"):
        self.batch, self.world, self.max_batch = batch, world, max_batch_size
        self.ctrl, self.device = ctrl_group, device
        self.dispatch, self.placement = dispatch, placement
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.incoming: collections.deque = collections.deque()
        self.waiting: collections.deque = collections.deque()
        self.cancels: set = set()
        self.reqs: dict = {}           # rid -> RequestState (submitted, not finished)
        self.per_rank = [0] * world
        self.closing = False
        self.error: Optional[BaseException] = None
        self.t0 = time.monotonic()
        # stats
        self.n_done = self.n_cancelled = self.n_error = 0
        self.prompt_tokens = self.completion_tokens = 0
        self.ttft_sum, self.ttft_n = 0.0, 0
        self.itl_sum, self.itl_n = 0.0, 0
        self.busy_s = 0.0
        self.imb_sum, self.imb_n = 0.0, 0
        self.traffic = [0, 0, 0]
        self.ops: list = []            # (control dict, threading.Event) applied on every rank between steps
        self.thread = threading.Thread(target=self._run, name="expertflow-scheduler", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ public (any thread)
    def submit(self, rid: str, prompt_ids: list, gen: GenerationConfig) -> RequestState:
        with self.lock:
            if self.error is not None:
                raise ExpertFlowError(f"engine failed earlier: {self.error!r}")
            if self.closing:
                from ..api_types import EngineClosedError
                raise EngineClosedError("engine is closed")
            if rid in self.reqs:
                raise ExpertFlowError(f"duplicate request id {rid!r}")
            st = RequestState(rid, len(prompt_ids), gen, time.monotonic())
            self.reqs[rid] = st
            self.incoming.append((st, list(prompt_ids)))
        self.wake.set()
        return st

    def cancel(self, rid: str) -> bool:
        with self.lock:
            if rid not in self.reqs:
                return False
            self.cancels.add(rid)
        self.wake.set()
        return True

    def counts(self) -> dict:
        with self.lock:
            return dict(waiting=len(self.waiting) + len(self.incoming), running=sum(self.per_rank),
                        per_rank=list(self.per_rank))

    def control(self, op: dict, timeout: float = 600.0) -> None:
        """Apply a control operation (for example {"set_policy": {...}}) on every rank between two steps; blocks."""
        done = threading.Event()
        with self.lock:
            if self.closing or self.error is not None:
                from ..api_types import EngineClosedError
                raise EngineClosedError("engine is closed or failed")
            self.ops.append((op, done))
        self.wake.set()
        if not done.wait(timeout):
            raise ExpertFlowError("control operation timed out")
        if self.error is not None:
            raise ExpertFlowError(f"engine failed: {self.error!r}")

    def reset_stats(self) -> None:
        with self.lock:
            self.t0 = time.monotonic()
            self.n_done = self.n_cancelled = self.n_error = 0
            self.prompt_tokens = self.completion_tokens = 0
            self.ttft_sum, self.ttft_n = 0.0, 0
            self.itl_sum, self.itl_n = 0.0, 0
            self.busy_s = 0.0
            self.imb_sum, self.imb_n = 0.0, 0
            self.traffic = [0, 0, 0]
            if self.device is not None and self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

    def stats(self) -> EngineStats:
        with self.lock:
            sent, recv, assign = self.traffic
            row = self.batch.H * self.batch.elem_bytes
            mem = None
            if self.device is not None and self.device.type == "cuda":
                mem = int(torch.cuda.max_memory_allocated(self.device))
            return EngineStats(
                requests_completed=self.n_done, prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens,
                uptime_s=time.monotonic() - self.t0,
                mean_ttft_s=self.ttft_sum / self.ttft_n if self.ttft_n else None,
                mean_itl_s=self.itl_sum / self.itl_n if self.itl_n else None,
                tokens_per_s=self.completion_tokens / self.busy_s if self.busy_s > 0 else None,
                world_size=self.world, dispatch=self.dispatch, placement=self.placement,
                moe_imbalance_mean=self.imb_sum / self.imb_n if self.imb_n else None, gpu_memory_bytes=mem,
                dispatch_bytes=sent * row if assign else None, combine_bytes=recv * row if assign else None,
                remote_fraction=sent / assign if assign else None)

    def close(self, timeout: float = 600.0) -> None:
        with self.lock:
            self.closing = True
        self.wake.set()
        self.thread.join(timeout)

    # ------------------------------------------------------------------ loop thread
    def _run(self):
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        try:
            while True:
                with self.lock:
                    while self.incoming:
                        self.waiting.append(self.incoming.popleft())
                    cancels, self.cancels = self.cancels, set()
                    ops, self.ops = self.ops, []
                    closing = self.closing
                if closing:
                    for _, ev in ops:
                        ev.set()
                    self._finish_all("cancelled")
                    break
                cancel_cmd = self._apply_cancels(cancels)
                admit = self._assign()
                if not admit and not cancel_cmd and not ops and sum(self.per_rank) == 0:
                    self.wake.wait(0.5)
                    self.wake.clear()
                    continue
                t = time.monotonic()
                cmd = dict(op="step", admit=admit, cancel=sorted(cancel_cmd))
                pol = {}
                for op, _ in ops:
                    pol.update(op.get("set_policy", {}))
                if pol:
                    cmd["set_policy"] = pol
                try:
                    outs = self._step(cmd)
                finally:
                    for _, ev in ops:
                        ev.set()
                if sum(self.per_rank) or admit:
                    self.busy_s += time.monotonic() - t
                self._handle(outs)
        except BaseException as e:  # report to every waiting caller, then stop
            log.exception("scheduler failed")
            with self.lock:
                self.error = e
            self._finish_all("error", repr(e))
        finally:
            if self.world > 1:
                try:
                    import torch.distributed as dist
                    dist.broadcast_object_list([dict(op="shutdown")], src=0, group=self.ctrl)
                except Exception:  # workers may already be gone
                    log.warning("could not send shutdown to workers")

    def _apply_cancels(self, cancels) -> set:
        send = set()
        for rid in cancels:
            st = self.reqs.get(rid)
            if st is None:
                continue
            if st.rank is None:  # still waiting for a slot
                self.waiting = collections.deque(w for w in self.waiting if w[0].rid != rid)
                self._finish(st, "cancelled")
            else:
                send.add(rid)
        return send

    def _assign(self) -> dict:
        admit: dict = {}
        while self.waiting:
            r = min(range(self.world), key=lambda i: (self.per_rank[i], i))
            if self.per_rank[r] >= self.max_batch:
                break
            st, ids = self.waiting.popleft()
            st.rank = r
            self.per_rank[r] += 1
            admit.setdefault(r, []).append((st.rid, ids, st.gen))
        return admit

    def _step(self, cmd) -> list:
        if self.world == 1:
            return [step_local(self.batch, cmd, 0, 1)]
        import torch.distributed as dist
        dist.broadcast_object_list([cmd], src=0, group=self.ctrl)
        mine = step_local(self.batch, cmd, 0, self.world, self.ctrl)
        outs: list[Any] = [None] * self.world
        dist.gather_object(mine, outs, dst=0, group=self.ctrl)
        return outs

    def _handle(self, outs) -> None:
        now = time.monotonic()
        # MoE load imbalance per forward pass and layer: max over ranks / mean over ranks
        with self.lock:
            for o in outs:
                for i in range(3):
                    self.traffic[i] += o[2][i]
        if self.world > 1:
            n_pass = len(outs[0][1])
            for p in range(n_pass):
                for j in range(len(outs[0][1][p])):
                    vals = [o[1][p][j] for o in outs]
                    m = sum(vals) / len(vals)
                    if m > 0:
                        self.imb_sum += max(vals) / m
                        self.imb_n += 1
        for ev, _, _ in outs:
            for rid, tok, delta, idx, fin, reason in ev:
                st = self.reqs.get(rid)
                if st is None:
                    continue
                if tok >= 0:
                    st.tokens.append(tok)
                    if st.t_first is None:
                        st.t_first = now
                    else:
                        self.itl_sum += now - st.t_last
                        self.itl_n += 1
                    st.t_last = now
                if delta:
                    st.parts.append(delta)
                st.q.put(TokenEvent(rid, tok, delta, idx, fin, reason if fin else None))
                if fin:
                    self.per_rank[st.rank] -= 1
                    self._finish(st, reason, emit=False)

    def _finish(self, st: RequestState, reason: str, error: Optional[str] = None, emit: bool = True) -> None:
        st.finish_reason, st.error, st.t_done = reason, error, time.monotonic()
        if emit:
            st.q.put(TokenEvent(st.rid, -1, "", len(st.tokens), True, reason))
        st.q.put(_DONE)
        with self.lock:
            self.reqs.pop(st.rid, None)
            if reason in ("stop", "length"):
                self.n_done += 1
                self.prompt_tokens += st.prompt_len
                self.completion_tokens += len(st.tokens)
                if st.t_first is not None:
                    self.ttft_sum += st.t_first - st.t_submit
                    self.ttft_n += 1
            elif reason == "cancelled":
                self.n_cancelled += 1
            else:
                self.n_error += 1
        st.done.set()

    def _finish_all(self, reason: str, error: Optional[str] = None) -> None:
        with self.lock:
            pending = list(self.reqs.values())
            self.incoming.clear()
        self.waiting.clear()
        for st in pending:
            if not st.done.is_set():
                self._finish(st, reason, error)
        self.per_rank = [0] * self.world
