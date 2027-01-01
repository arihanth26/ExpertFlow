"""HTTP load generator for any server implementing the OpenAI completions or chat completions streaming API.

Each request streams (``stream: true``) so TTFT and inter-chunk latency are observable. Token counts come from the
server's usage block (``stream_options.include_usage``); if the server does not return usage, the number of non-empty
content chunks is used instead and the run is flagged ``tokens_from_chunks``. ITL is measured between content chunks,
which equals inter-token latency only when the server sends one token per chunk (ExpertFlow does).
429 responses are recorded as failures, never retried, so backpressure is visible in the results.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Optional

from .workload import Item


async def _one(client, path: str, body: dict, headers: dict, t0: float, scheduled: float, chat: bool) -> dict:
    rec = dict(idx=body.pop("_idx"), scheduled_s=scheduled, sent_s=time.perf_counter() - t0, token_times_s=[],
               n_out=0, n_prompt=None, finish=None, error=None, end_s=None, chunks=0, usage=False, done=False)
    try:
        async with client.stream("POST", path, json=body, headers=headers) as r:
            if r.status_code != 200:
                txt = (await r.aread()).decode("utf-8", "replace")
                code = ""
                try:
                    code = json.loads(txt)["error"].get("code") or ""
                except Exception:  # noqa: BLE001
                    pass
                rec["error"] = f"HTTP {r.status_code}{' ' + code if code else ''}: {txt[:200]}"
            else:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        rec["done"] = True
                        break
                    obj = json.loads(data)
                    if "error" in obj:
                        rec["error"] = f"stream error {obj['error'].get('code')}: {obj['error'].get('message')}"
                        break
                    if obj.get("usage"):
                        rec["n_out"] = int(obj["usage"]["completion_tokens"])
                        rec["n_prompt"] = int(obj["usage"]["prompt_tokens"])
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
    if not rec["usage"]:
        rec["n_out"] = rec["chunks"]
    return rec


async def run_async(url: str, model: str, items: list[Item], endpoint: str = "completions", concurrency: int = 1,
                    api_key: Optional[str] = None, timeout_s: float = 600.0, temperature: float = 0.0,
                    top_p: Optional[float] = None, seed: Optional[int] = None, include_usage: bool = True
                    ) -> tuple[list[dict], float, dict]:
    import httpx  # noqa: PLC0415

    chat = endpoint == "chat"
    path = "/v1/chat/completions" if chat else "/v1/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    open_loop = any(it.arrival_s is not None for it in items)

    def body(it: Item) -> dict:
        b: dict = {"model": model, "max_tokens": it.max_tokens, "temperature": temperature, "stream": True,
                   "_idx": it.idx}
        if include_usage:
            b["stream_options"] = {"include_usage": True}
        if top_p is not None:
            b["top_p"] = top_p
        if seed is not None:
            b["seed"] = seed + it.idx
        if chat:
            b["messages"] = it.messages or [{"role": "user", "content": it.prompt}]
        else:
            if it.prompt is None:
                raise ValueError("completions endpoint needs prompt items; use --endpoint chat for messages")
            b["prompt"] = it.prompt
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
    flags = {"tokens_from_chunks": any(not r["usage"] for r in records if r["error"] is None),
             "itl_unit": "content chunk"}
    records.sort(key=lambda r: r["idx"])
    return records, elapsed, flags


def run(*args, **kw):
    return asyncio.run(run_async(*args, **kw))
