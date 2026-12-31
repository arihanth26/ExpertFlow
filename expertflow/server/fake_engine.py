"""Deterministic CPU engine implementing ``EngineProtocol`` for tests, demos and load-generator checks.

FakeEngine performs no model inference. It tokenizes on whitespace and emits words taken from the prompt (echo mode)
or a fixed counter sequence (counter mode), with an optional per-token delay. Results produced with it measure the
serving stack only and must never be reported as model or engine performance. ``EngineStats`` fields that only a real
engine can measure (MoE imbalance, GPU memory) stay ``None``.
"""
from __future__ import annotations

import random
import threading
import time
import uuid
import zlib
from typing import Iterator, Literal, Optional, Sequence

from ..api_types import (EngineClosedError, EngineConfig, EngineStats, GenerationConfig, Response, TokenEvent,
                         Usage)

FAKE_MODEL = "expertflow/fake-echo"


def _token_id(word: str) -> int:
    return zlib.crc32(word.encode("utf-8")) % 50_000


class FakeEngine:
    """Synchronous, thread-safe fake engine.

    Args:
        config: engine configuration (only ``model`` and ``max_seq_len`` are used).
        token_delay_s: sleep before each emitted token (simulates decode time).
        first_token_delay_s: extra sleep before the first token (simulates prefill); defaults to ``token_delay_s``.
        mode: ``"echo"`` repeats prompt words cyclically, ``"counter"`` emits ``t0 t1 t2 ...``.
        fail_after: raise ``RuntimeError`` after this many tokens (error-path testing).
    """

    thread_safe = True

    def __init__(self, config: Optional[EngineConfig] = None, token_delay_s: float = 0.0,
                 first_token_delay_s: Optional[float] = None, mode: Literal["echo", "counter"] = "echo",
                 fail_after: Optional[int] = None):
        self.config = config or EngineConfig(model=FAKE_MODEL, device="cpu")
        self.token_delay_s = float(token_delay_s)
        self.first_token_delay_s = self.token_delay_s if first_token_delay_s is None else float(first_token_delay_s)
        self.mode = mode
        self.fail_after = fail_after
        self._lock = threading.Lock()
        self._cancelled: set[str] = set()
        self._active: set[str] = set()
        self._closed = False
        self._t0 = time.monotonic()
        self._completed = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._ttft: list[float] = []
        self._itl_sum = 0.0
        self._itl_n = 0
        self._gen_time = 0.0
        self.cancel_calls: list[str] = []      # inspected by tests

    # ---------------------------------------------------------------- helpers (not part of EngineProtocol)
    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def apply_chat_template(self, messages: Sequence[dict]) -> str:
        parts = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content)
            parts.append(f"<|{m.get('role', 'user')}|> {content}")
        return " ".join(parts) + " <|assistant|>"

    def _words(self, prompt: str, cfg: GenerationConfig) -> Iterator[str]:
        if self.mode == "counter":
            i = 0
            while True:
                yield f"t{i}"
                i += 1
        words = [w for w in prompt.split() if not (w.startswith("<|") and w.endswith("|>"))] or ["empty"]
        if cfg.temperature > 0:
            seed = cfg.seed if cfg.seed is not None else zlib.crc32(prompt.encode("utf-8"))
            rng = random.Random(seed)
            while True:
                yield rng.choice(words)
        i = 0
        while True:
            yield words[i % len(words)]
            i += 1

    # ---------------------------------------------------------------- EngineProtocol
    def stream(self, prompt: str, config: Optional[GenerationConfig] = None,
               request_id: Optional[str] = None) -> Iterator[TokenEvent]:
        cfg = config or GenerationConfig()
        cfg.validate()
        if self._closed:
            raise EngineClosedError("engine is closed")
        rid = request_id or f"fake-{uuid.uuid4().hex}"
        n_prompt = self.count_tokens(prompt)
        return self._stream(prompt, cfg, rid, n_prompt)

    def _stream(self, prompt, cfg, rid, n_prompt) -> Iterator[TokenEvent]:
        with self._lock:
            self._active.add(rid)
        t_start = time.monotonic()
        last = None
        text = ""
        n = 0
        finish = "length"
        try:
            words = self._words(prompt, cfg)
            while n < cfg.max_new_tokens:
                time.sleep(self.first_token_delay_s if n == 0 else self.token_delay_s)
                with self._lock:
                    if rid in self._cancelled:
                        finish = "cancelled"
                        break
                if self._closed:
                    finish = "cancelled"
                    break
                if self.fail_after is not None and n >= self.fail_after:
                    raise RuntimeError("FakeEngine: injected failure")
                w = next(words)
                piece = w + " "
                cut = None
                for s in cfg.stop:
                    j = (text + piece).find(s)
                    if s and j >= 0 and (cut is None or j < cut):
                        cut = j
                now = time.monotonic()
                if n == 0:
                    with self._lock:
                        self._ttft.append(now - t_start)
                elif last is not None:
                    with self._lock:
                        self._itl_sum += now - last
                        self._itl_n += 1
                last = now
                if cut is not None:
                    piece = (text + piece)[len(text):cut] if cut >= len(text) else ""
                    finish = "stop"
                    n += 1
                    text += piece
                    yield TokenEvent(request_id=rid, token_id=_token_id(w), text=piece, index=n - 1,
                                     finished=True, finish_reason="stop")
                    return
                n += 1
                text += piece
                done = n >= cfg.max_new_tokens
                yield TokenEvent(request_id=rid, token_id=_token_id(w), text=piece, index=n - 1,
                                 finished=done, finish_reason="length" if done else None)
            if finish == "cancelled":
                # terminal sentinel without a token (token_id -1)
                yield TokenEvent(request_id=rid, token_id=-1, text="", index=n, finished=True,
                                 finish_reason="cancelled")
        finally:
            with self._lock:
                self._active.discard(rid)
                self._cancelled.discard(rid)
                self._completed += 1
                self._prompt_tokens += n_prompt
                self._completion_tokens += n
                self._gen_time += time.monotonic() - t_start

    def generate(self, prompts: str | Sequence[str], config: Optional[GenerationConfig] = None,
                 request_id: Optional[str] = None) -> Response | list[Response]:
        if isinstance(prompts, str):
            return self._generate_one(prompts, config, request_id)
        return [self._generate_one(p, config, None) for p in prompts]

    def _generate_one(self, prompt, config, request_id) -> Response:
        t0 = time.monotonic()
        ttft = None
        text, ids, finish, rid = "", [], "length", request_id
        for ev in self.stream(prompt, config, request_id):
            rid = ev.request_id
            if ev.token_id >= 0:
                if ttft is None:
                    ttft = time.monotonic() - t0
                ids.append(ev.token_id)
                text += ev.text
            if ev.finished:
                finish = ev.finish_reason or "length"
        return Response(request_id=rid or "", text=text, token_ids=ids, finish_reason=finish,
                        usage=Usage(self.count_tokens(prompt), len(ids)), ttft_s=ttft,
                        latency_s=time.monotonic() - t0)

    def chat(self, messages: Sequence[dict], config: Optional[GenerationConfig] = None) -> Response:
        return self._generate_one(self.apply_chat_template(messages), config, None)

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            self.cancel_calls.append(request_id)
            if request_id in self._active:
                self._cancelled.add(request_id)
                return True
            return False

    def stats(self) -> EngineStats:
        with self._lock:
            return EngineStats(
                requests_completed=self._completed, prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens, uptime_s=time.monotonic() - self._t0,
                mean_ttft_s=sum(self._ttft) / len(self._ttft) if self._ttft else None,
                mean_itl_s=self._itl_sum / self._itl_n if self._itl_n else None,
                tokens_per_s=self._completion_tokens / self._gen_time if self._gen_time > 0 else None,
                world_size=1, dispatch=self.config.moe.dispatch if self.config.moe.dispatch != "auto" else "primary",
                placement=self.config.moe.placement)

    def close(self) -> None:
        self._closed = True
