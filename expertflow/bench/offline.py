"""In-process workload driver over ``EngineProtocol`` (no HTTP).

Modes:
    stream  one ``engine.stream`` call per request on worker threads; per-token timing.
            closed loop: ``concurrency`` workers issue the next request as soon as their previous one finishes.
            open loop:   requests are issued at their scheduled Poisson arrival; at most ``concurrency`` run at once
                         and the rest wait (that wait counts toward TTFT).
    batch   ``engine.generate(list)`` in chunks of ``engine.config.max_batch_size``; measures throughput and E2E,
            with TTFT only when the engine reports ``Response.ttft_s``.

Concurrency above 1 calls the engine from several threads: use it only with an engine that is thread safe
(``engine.thread_safe`` is True), otherwise the driver refuses.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from ..api_types import GenerationConfig
from ..server.runtime import EngineAdapter
from .workload import Item


def _prompts(engine, items: list[Item]) -> list[str]:
    ad = EngineAdapter(engine)
    out = []
    for it in items:
        if it.prompt is not None:
            out.append(it.prompt)
        else:
            p = ad.render_chat(it.messages)
            if p is None:
                raise ValueError("chat items need an engine that exposes apply_chat_template or a tokenizer")
            out.append(p)
    return out


def _gen_cfg(it: Item, temperature: float, top_p: float, seed: Optional[int]) -> GenerationConfig:
    return GenerationConfig(max_new_tokens=it.max_tokens, temperature=temperature, top_p=top_p,
                            seed=None if seed is None else seed + it.idx)


def run(engine, items: list[Item], mode: str = "stream", concurrency: int = 1, temperature: float = 0.0,
        top_p: float = 1.0, seed: Optional[int] = 0, rid_prefix: str = "bench") -> tuple[list[dict], float]:
    """Run ``items`` once. Returns (records, elapsed_s); see ``stats`` for the record format."""
    if concurrency > 1 and mode == "stream" and not getattr(engine, "thread_safe", False):
        raise ValueError("concurrency > 1 needs a thread-safe engine (engine.thread_safe = True); use --mode batch "
                         "for engine-side batching or --concurrency 1")
    prompts = _prompts(engine, items)
    ad = EngineAdapter(engine)
    n_prompt = [ad.count_tokens(p) if ad.can_count_tokens else None for p in prompts]
    if mode == "batch":
        return _run_batch(engine, items, prompts, n_prompt, temperature, top_p, seed)
    records: list[Optional[dict]] = [None] * len(items)
    open_loop = any(it.arrival_s is not None for it in items)
    t0 = time.perf_counter()

    def one(i: int, scheduled: float):
        it = items[i]
        cfg = _gen_cfg(it, temperature, top_p, seed)
        rec = dict(idx=it.idx, scheduled_s=scheduled, sent_s=time.perf_counter() - t0, token_times_s=[], n_out=0,
                   n_prompt=n_prompt[i], finish=None, error=None, end_s=None)
        try:
            for ev in engine.stream(prompts[i], cfg, request_id=f"{rid_prefix}-{it.idx}"):
                t = time.perf_counter() - t0
                if ev.token_id is not None and ev.token_id >= 0:
                    rec["n_out"] += 1
                    rec["token_times_s"].append(t)
                if ev.finished:
                    rec["finish"] = ev.finish_reason
                    break
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        if rec["finish"] is None and rec["error"] is None:
            rec["error"] = "incomplete stream: no finish reason"
        rec["end_s"] = time.perf_counter() - t0
        if rec["finish"] in ("cancelled", "error") and rec["error"] is None:
            rec["error"] = f"finish_reason={rec['finish']}"
        records[i] = rec

    if open_loop:
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="bench") as ex:
            futs = []
            for i, it in enumerate(items):
                delay = t0 + (it.arrival_s or 0.0) - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                futs.append(ex.submit(one, i, it.arrival_s or 0.0))
            for f in futs:
                f.result()
    else:
        nxt = [0]
        lock = threading.Lock()

        def worker():
            while True:
                with lock:
                    i = nxt[0]
                    nxt[0] += 1
                if i >= len(items):
                    return
                one(i, time.perf_counter() - t0)

        ts = [threading.Thread(target=worker, name=f"bench-{k}") for k in range(concurrency)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    elapsed = max((r["end_s"] for r in records if r), default=time.perf_counter() - t0)
    return [r for r in records if r is not None], elapsed


def _run_batch(engine, items, prompts, n_prompt, temperature, top_p, seed):
    bs = max(1, int(getattr(engine.config, "max_batch_size", 16) or 16))
    t0 = time.perf_counter()
    records = []
    for a in range(0, len(items), bs):
        chunk = list(range(a, min(a + bs, len(items))))
        cfg = _gen_cfg(items[chunk[0]], temperature, top_p, seed)
        cfg = GenerationConfig(**{**cfg.__dict__, "max_new_tokens": max(items[i].max_tokens for i in chunk)})
        sent = time.perf_counter() - t0
        err = None
        try:
            resps = engine.generate([prompts[i] for i in chunk], cfg)
        except Exception as e:  # noqa: BLE001
            resps, err = [None] * len(chunk), f"{type(e).__name__}: {e}"[:300]
        end = time.perf_counter() - t0
        if len(resps) != len(chunk):
            raise ValueError("batch response count differs from submitted request count")
        for i, r in zip(chunk, resps):
            failure = err
            if not r or not r.finish_reason or r.finish_reason in ("cancelled", "error"):
                failure = err or "incomplete or failed batch response"
            records.append(dict(idx=items[i].idx, scheduled_s=0.0, sent_s=sent, token_times_s=[],
                                n_out=r.usage.completion_tokens if r else 0,
                                n_prompt=r.usage.prompt_tokens if r else n_prompt[i],
                                ttft_engine_s=r.ttft_s if r else None,
                                finish=r.finish_reason if r else None, error=failure, end_s=end))
    return records, (time.perf_counter() - t0)
