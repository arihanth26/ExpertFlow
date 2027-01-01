"""HTTP load generator for any server implementing the OpenAI completions or chat completions streaming API.

The same request body goes to every server (ExpertFlow, vLLM, SGLang or any other engine with this API subset), so
results need no per-engine special casing. Each request streams (``stream: true``) so TTFT and inter-chunk latency
are observable. Token counts come from the server's usage block (``stream_options.include_usage``); if the server
does not return usage, the number of non-empty content chunks is used instead and the run is flagged
``tokens_from_chunks``. ITL is measured between content chunks, which equals inter-token latency only when the server
sends one token per chunk; ``chunks_per_token`` in the summary shows how close a run is to that.
429 responses are recorded as failures, never retried, so backpressure is visible in the results.

Per-request records keep the termination evidence the rescorer needs: ``finish`` (the last finish_reason seen),
``done`` (``data: [DONE]`` received), ``usage`` (a usage block with completion_tokens was received) and the requested
``max_tokens``.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Optional

from .workload import Item


def _error_text(obj: dict) -> Optional[str]:
    """Error payload inside an SSE stream: OpenAI/vLLM ``{"error": {...}}`` or the older ``{"object": "error"}``."""
    err = obj.get("error")
    if isinstance(err, dict):
        return f"stream error {err.get('code')}: {err.get('message')}"
    if err:
        return f"stream error: {err}"
    if obj.get("object") == "error":
        return f"stream error {obj.get('code')}: {obj.get('message')}"
    return None


async def _one(client, path: str, body: dict, headers: dict, t0: float, scheduled: float, chat: bool) -> dict:
    rec = dict(idx=body.pop("_idx"), scheduled_s=scheduled, sent_s=time.perf_counter() - t0, token_times_s=[],
               n_out=0, n_prompt=None, finish=None, error=None, end_s=None, chunks=0, usage=False, done=False,
               max_tokens=body.get("max_tokens"))
    try:
        async with client.stream("POST", path, json=body, headers=headers) as r:
            if r.status_code != 200:
                txt = (await r.aread()).decode("utf-8", "replace")
                code = ""
                try:
                    code = json.loads(txt)["error"].get("code") or ""
                except Exception:  # noqa: BLE001
                    pass
                rec["error"] = f"HTTP {r.status_code}{' ' + str(code) if code else ''}: {txt[:200]}"
            else:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        rec["done"] = True
                        break
                    obj = json.loads(data)
                    err = _error_text(obj) if isinstance(obj, dict) else "stream error: non-object event"
                    if err:
                        rec["error"] = err[:300]
                        break
                    u = obj.get("usage")
                    if isinstance(u, dict) and u.get("completion_tokens") is not None:
                        # with continuous usage stats every chunk carries usage: the last one wins
                        rec["n_out"] = int(u["completion_tokens"])
                        rec["n_prompt"] = None if u.get("prompt_tokens") is None else int(u["prompt_tokens"])
                        rec["usage"] = True
                    for ch in obj.get("choices") or []:
                        text = (ch.get("delta") or {}).get("content") if chat else ch.get("text")
                        if text:
                            rec["token_times_s"].append(time.perf_counter() - t0)
                            rec["chunks"] += 1
                        if ch.get("finish_reason"):
                            rec["finish"] = ch["finish_reason"]
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    rec["end_s"] = time.perf_counter() - t0
    if rec["error"] is None and not (rec["done"] or rec["finish"]):
        rec["error"] = "incomplete stream: no finish reason or [DONE]"
    if rec["error"] is None and rec["finish"] in ("error", "abort", "cancelled"):
        rec["error"] = f"finish_reason={rec['finish']}"
    if not rec["usage"]:
        rec["n_out"] = rec["chunks"]
    return rec


def request_body(model: str, it: Item, chat: bool, temperature: float = 0.0, top_p: Optional[float] = None,
                 seed: Optional[int] = None, include_usage: bool = True, ignore_eos: bool = False) -> dict:
    """The JSON body sent for one item. Identical for every server; ``ignore_eos`` is an extension that ExpertFlow,
    vLLM and SGLang accept (it keeps generating to ``max_tokens`` so every engine does the same amount of work)."""
    b: dict = {"model": model, "max_tokens": it.max_tokens, "temperature": temperature, "stream": True}
    if include_usage:
        b["stream_options"] = {"include_usage": True}
    if top_p is not None:
        b["top_p"] = top_p
    if seed is not None:
        b["seed"] = seed + it.idx
    if ignore_eos:
        b["ignore_eos"] = True
    if chat:
        b["messages"] = it.messages or [{"role": "user", "content": it.prompt}]
    else:
        if it.prompt is None:
            raise ValueError("completions endpoint needs prompt items; use --endpoint chat for messages")
        b["prompt"] = it.prompt
    return b


async def run_async(url: str, model: str, items: list[Item], endpoint: str = "completions", concurrency: int = 1,
                    api_key: Optional[str] = None, timeout_s: float = 600.0, temperature: float = 0.0,
                    top_p: Optional[float] = None, seed: Optional[int] = None, include_usage: bool = True,
                    ignore_eos: bool = False) -> tuple[list[dict], float, dict]:
    import httpx  # noqa: PLC0415

    chat = endpoint == "chat"
    path = "/v1/chat/completions" if chat else "/v1/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    open_loop = any(it.arrival_s is not None for it in items)

    def body(it: Item) -> dict:
        b = request_body(model, it, chat, temperature, top_p, seed, include_usage, ignore_eos)
        b["_idx"] = it.idx
        return b

    limits = httpx.Limits(max_connections=max(concurrency, 1) + 4, max_keepalive_connections=max(concurrency, 1))
    async with httpx.AsyncClient(base_url=url.rstrip("/"), timeout=httpx.Timeout(timeout_s), limits=limits) as c:
        t0 = time.perf_counter()
        if open_loop:
            sem = asyncio.Semaphore(concurrency)

            async def gated(it):
                async with sem:
                    return await _one(c, path, body(it), headers, t0, it.arrival_s or 0.0, chat)

            tasks = []
            for it in items:
                delay = t0 + (it.arrival_s or 0.0) - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(asyncio.ensure_future(gated(it)))
            records = list(await asyncio.gather(*tasks))
        else:
            queue = list(items)
            records = []

            async def worker():
                while queue:
                    it = queue.pop(0)
                    records.append(await _one(c, path, body(it), headers, t0, time.perf_counter() - t0, chat))

            await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed = max((r["end_s"] for r in records), default=time.perf_counter() - t0)
    ok = [r for r in records if r["error"] is None]
    tok = sum(r["n_out"] for r in ok if r["usage"])
    flags = {"tokens_from_chunks": any(not r["usage"] for r in ok),
             "itl_unit": "content chunk",
             "chunks_per_token": (sum(r["chunks"] for r in ok if r["usage"]) / tok) if tok else None,
             "ignore_eos": ignore_eos}
    if ignore_eos:
        flags["budget_mismatch"] = sum(1 for r in ok if r["usage"] and r["n_out"] != r["max_tokens"])
    records.sort(key=lambda r: r["idx"])
    return records, elapsed, flags


def run(*args, **kw):
    return asyncio.run(run_async(*args, **kw))
