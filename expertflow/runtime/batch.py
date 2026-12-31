"""Per-rank model execution for continuous batching.

Each rank (data-parallel attention, expert-parallel MoE) owns a ``LocalBatch``: the sequences assigned to it,
one left-padded KV cache for all of its active sequences, and the sampling state of each sequence.

A scheduler step on every rank is:
  1. apply cancellations and admissions sent by rank 0;
  2. decode phase: if any rank has active sequences, every rank runs one forward pass (a rank with nothing
     to decode runs an empty MoE pass so the expert-parallel collectives stay matched);
  3. prefill phase: if any rank has newly admitted sequences, every rank runs one prefill forward pass (or an
     empty MoE pass). Prefilled sequences produce their first token and join the active batch.
Prefill and decode are separate forward passes; admission happens only between steps.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from ..api_types import GenerationConfig
from . import kvcache
from .sampling import make_generator, sample_batch
from .text import TextTracker

# Event tuple sent from the owning rank to rank 0 (picklable, small):
# (request_id, token_id, text_delta, index, finished, finish_reason)


@dataclass
class Seq:
    rid: str
    prompt: list
    gen: GenerationConfig
    tokens: list = field(default_factory=list)
    rng: Optional[torch.Generator] = None
    tracker: Optional[TextTracker] = None

    @property
    def sample_params(self):
        g = self.gen
        return (g.temperature, g.top_k, g.top_p, self.rng)


class LocalBatch:
    def __init__(self, model, moe: dict, ctx, config, tokenizer, eos_ids, max_seq_len: int, pad_id: int = 0):
        self.model, self.ctx, self.config, self.tok = model, ctx, config, tokenizer
        self.layers = [moe[k] for k in sorted(moe)]
        self.eos = set(int(e) for e in eos_ids)
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id
        self.H = config.hidden_size
        self.dtype = next(model.parameters()).dtype
        self.pending: list = []
        self.active: list = []
        self.cache: Any = None
        self.mask: Any = None
        self.pos: Any = None
        self.next: Any = None
        self.phase_ms: dict = {}     # accumulated per-phase MoE timings when ctx.profile is on
        self.forward_ms = {"prefill": 0.0, "decode": 0.0, "idle": 0.0}
        self.forward_count = {"prefill": 0, "decode": 0, "idle": 0}
        self.traffic = [0, 0, 0]     # since last take_traffic(): sent_remote, recv_remote, assignments
        self.elem_bytes = torch.tensor([], dtype=self.dtype).element_size()

    # ------------------------------------------------------------------ bookkeeping
    @property
    def n_seqs(self) -> int:
        return len(self.pending) + len(self.active)

    def admit(self, items) -> None:
        """items: iterable of (rid, prompt_ids, GenerationConfig)."""
        for rid, prompt, gen in items:
            self.pending.append(Seq(rid, list(prompt), gen, rng=make_generator(gen.seed) if gen.temperature > 0 else None,
                                    tracker=TextTracker(self.tok, gen.stop)))

    def cancel(self, rids) -> list:
        rids = set(rids)
        if not rids:
            return []
        ev = []
        for s in [s for s in self.pending if s.rid in rids]:
            ev.append((s.rid, -1, "", len(s.tokens), True, "cancelled"))
        self.pending = [s for s in self.pending if s.rid not in rids]
        keep = [i for i, s in enumerate(self.active) if s.rid not in rids]
        if len(keep) < len(self.active):
            for s in self.active:
                if s.rid in rids:
                    ev.append((s.rid, -1, s.tracker.flush() if s.tracker else "", len(s.tokens), True, "cancelled"))
            self._keep(keep)
        return ev

    # ------------------------------------------------------------------ token handling
    def _is_eos(self, s: Seq, tok: int) -> bool:
        return tok in self.eos and not s.gen.ignore_eos

    def _finish_reason(self, s: Seq, tok: int, stopped: bool) -> Optional[str]:
        if self._is_eos(s, tok) or stopped:
            return "stop"
        if len(s.tokens) >= s.gen.max_new_tokens or len(s.prompt) + len(s.tokens) >= self.max_seq_len:
            return "length"
        return None

    def _accept(self, seqs, toks) -> tuple:
        """Record sampled tokens. Returns (events, indices of sequences that continue)."""
        ev, keep = [], []
        for i, (s, t) in enumerate(zip(seqs, toks)):
            s.tokens.append(int(t))
            eos = self._is_eos(s, int(t))
            if eos:
                delta, stopped = s.tracker.flush(), False
            else:
                delta, stopped = s.tracker.add(t)
            reason = self._finish_reason(s, int(t), stopped)
            if reason is not None and not stopped and not eos:
                delta += s.tracker.flush()
            ev.append((s.rid, int(t), delta, len(s.tokens) - 1, reason is not None, reason))
            if reason is None:
                keep.append(i)
        return ev, keep

    def _keep(self, keep) -> None:
        if len(keep) == len(self.active):
            return
        if not keep:
            self.active, self.cache, self.mask, self.pos, self.next = [], None, None, None, None
            return
        ki = torch.as_tensor(keep, device=self.ctx.device, dtype=torch.long)
        self.cache, self.mask = kvcache.select(self.cache, self.mask, ki)
        self.pos, self.next = self.pos[ki], self.next[ki]
        self.active = [self.active[i] for i in keep]
        self.cache, self.mask = kvcache.compact(self.config, self.cache, self.mask)

    # ------------------------------------------------------------------ forward passes
    def _drain_moe(self) -> list:
        """Per MoE layer call: tokens received by this rank (its expert load). Clears layer stats."""
        loads = []
        tr = self.traffic
        for m in self.layers:
            for st in m.stats:
                loads.append(int(st["recv"]))
                tr[0] += int(st["sent_remote"])
                tr[1] += int(st["recv_remote"])
                tr[2] += int(st["tokens"]) * m.top_k
                if self.ctx.profile:
                    for k, v in st["timer"].read().items():
                        self.phase_ms[k] = self.phase_ms.get(k, 0.0) + float(v)
            m.stats.clear()
        return loads

    def take_traffic(self) -> list:
        t, self.traffic = self.traffic, [0, 0, 0]
        return t

    def set_policy(self, **kw) -> None:
        for m in self.layers:
            m.set_policy(**kw)

    def _timed(self, kind, fn):
        t = time.perf_counter()
        r = fn()
        if self.ctx.is_cuda() and self.ctx.profile:
            torch.cuda.synchronize(self.ctx.device)
        self.forward_ms[kind] += (time.perf_counter() - t) * 1e3
        self.forward_count[kind] += 1
        return r

    @torch.inference_mode()
    def idle_pass(self) -> list:
        def run():
            empty = torch.empty(0, self.H, device=self.ctx.device, dtype=self.dtype)
            self.ctx.valid = None
            for m in self.layers:
                m(empty)
        self._timed("idle", run)
        self.ctx.step += 1
        return self._drain_moe()

    @torch.inference_mode()
    def prefill(self) -> tuple:
        """Prefill all pending sequences. Returns (events, moe_loads)."""
        from transformers import DynamicCache
        seqs, self.pending = self.pending, []
        dev = self.ctx.device
        B, L = len(seqs), max(len(s.prompt) for s in seqs)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for i, s in enumerate(seqs):
            n = len(s.prompt)
            ids[i, L - n:] = torch.as_tensor(s.prompt, dtype=torch.long)
            mask[i, L - n:] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        cache = DynamicCache(config=self.config)

        def run():
            self.ctx.valid = mask.reshape(-1).bool()
            try:
                return self.model(input_ids=ids, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True,
                                  logits_to_keep=1)
            finally:
                self.ctx.valid = None
        out = self._timed("prefill", run)
        self.ctx.step += 1
        loads = self._drain_moe()
        toks = sample_batch(out.logits[:, -1], [s.sample_params for s in seqs])
        kvcache.zero_padding(cache, mask)
        ev, keep = self._accept(seqs, toks)
        if keep:
            ki = torch.as_tensor(keep, device=dev, dtype=torch.long)
            cache, mask = kvcache.select(cache, mask, ki)
            cache, mask = kvcache.compact(self.config, cache, mask)
            npos = pos[:, -1][ki]
            nnext = torch.as_tensor([toks[i] for i in keep], device=dev, dtype=torch.long)
            nseqs = [seqs[i] for i in keep]
            if not self.active:
                self.cache, self.mask, self.pos, self.next, self.active = cache, mask, npos, nnext, nseqs
            else:
                self.cache, self.mask = kvcache.concat(self.config, self.cache, self.mask, cache, mask)
                self.pos = torch.cat([self.pos, npos])
                self.next = torch.cat([self.next, nnext])
                self.active = self.active + nseqs
        return ev, loads

    @torch.inference_mode()
    def decode(self) -> tuple:
        """One decode step for all active sequences. Returns (events, moe_loads)."""
        self.mask = torch.cat([self.mask, torch.ones_like(self.mask[:, :1])], 1)
        self.pos = self.pos + 1

        def run():
            self.ctx.valid = None
            return self.model(input_ids=self.next[:, None], attention_mask=self.mask, position_ids=self.pos[:, None],
                              cache=self.cache, use_cache=True)
        out = self._timed("decode", run)
        self.ctx.step += 1
        loads = self._drain_moe()
        toks = sample_batch(out.logits[:, -1], [s.sample_params for s in self.active])
        ev, keep = self._accept(self.active, toks)
        self.next = torch.as_tensor(toks, device=self.ctx.device, dtype=torch.long)
        self._keep(keep)
        return ev, loads
