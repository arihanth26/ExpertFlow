"""Bridges the synchronous engine to the asyncio server.

* ``Admission``: FIFO concurrency limiter with a bounded wait queue (backpressure). A slot is released only when the
  engine call really ends, so requests that time out or disconnect keep their slot until the engine stops them.
* ``Runtime``: runs engine calls on a dedicated thread pool (``max_concurrency`` threads), forwards streamed
  ``TokenEvent`` objects to the event loop through ``call_soon_threadsafe`` and cancels engine requests on timeout,
  client disconnect or shutdown.
* ``EngineAdapter``: capability detection for optional engine methods that are not part of ``EngineProtocol``.
* ``StopMatcher``: server-side stop-sequence handling for streamed text, independent of engine support.
"""
from __future__ import annotations

import asyncio
import collections
import inspect
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional, Sequence

from .errors import queue_full, timeout_error, unavailable

log = logging.getLogger("expertflow.server")


class EngineAdapter:
    """Optional engine capabilities, detected once.

    count_tokens(text) -> int: ``engine.count_tokens`` if present, else ``engine.tokenizer`` (no special tokens).
    render_chat(messages) -> str: ``engine.apply_chat_template`` if present, else the tokenizer chat template.
    Either returns ``None`` when the engine offers no way to compute it.
    """

    def __init__(self, engine):
        self.engine = engine
        self._count = getattr(engine, "count_tokens", None)
        self._render = getattr(engine, "apply_chat_template", None)
        self._tok = getattr(engine, "tokenizer", None)
        try:
            self.generate_takes_request_id = "request_id" in inspect.signature(engine.generate).parameters
        except (TypeError, ValueError):
            self.generate_takes_request_id = False

    @property
    def can_count_tokens(self) -> bool:
        return callable(self._count) or self._tok is not None

    @property
    def can_render_chat(self) -> bool:
        return callable(self._render) or (self._tok is not None and hasattr(self._tok, "apply_chat_template"))

    def count_tokens(self, text: str) -> Optional[int]:
        if callable(self._count):
            return int(self._count(text))
        if self._tok is not None:
            return len(self._tok(text, add_special_tokens=False)["input_ids"])
        return None

    def render_chat(self, messages: Sequence[dict]) -> Optional[str]:
        if callable(self._render):
            return self._render(list(messages))
        if self._tok is not None and hasattr(self._tok, "apply_chat_template"):
            return self._tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
        return None


class StopMatcher:
    """Incremental stop-sequence matcher. Holds back text that could be the start of a stop sequence."""

    def __init__(self, stops: Sequence[str]):
        self.stops = [s for s in stops if s]
        self.buf = ""

    def feed(self, text: str) -> tuple[str, bool]:
        if not self.stops:
            return text, False
        self.buf += text
        hits = [i for i in (self.buf.find(s) for s in self.stops) if i >= 0]
        if hits:
            out, self.buf = self.buf[:min(hits)], ""
            return out, True
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        cut = len(self.buf) - hold
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out, False

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return out


class Admission:
    """FIFO slot limiter with a bounded wait queue. All methods run on the event loop thread."""

    def __init__(self, slots: int, max_queue: int, retry_after_s: int = 1, on_change: Optional[Callable] = None):
        self.free = slots
        self.max_queue = max_queue
        self.retry_after_s = retry_after_s
        self.waiters: collections.deque = collections.deque()
        self.running = 0
        self.on_change = on_change or (lambda: None)

    @property
    def waiting(self) -> int:
        return sum(1 for f in self.waiters if not f.done())

    async def acquire(self, timeout_s: float) -> None:
        if self.free > 0 and not self.waiting:
            self.free -= 1
            self.running += 1
            self.on_change()
            return
        if self.waiting >= self.max_queue:
            raise queue_full(self.retry_after_s)
        fut = asyncio.get_running_loop().create_future()
        self.waiters.append(fut)
        self.on_change()
        try:
            await asyncio.wait_for(fut, max(timeout_s, 0.0))
        except BaseException:
            if fut.done() and not fut.cancelled():
                self.running += 1        # slot was handed to us while we were being cancelled: give it back
                self.release()
            else:
                fut.cancel()
                try:
                    self.waiters.remove(fut)
                except ValueError:
                    pass
            self.on_change()
            raise
        self.running += 1
        self.on_change()

    def release(self) -> None:
        self.running -= 1
        while self.waiters:
            f = self.waiters.popleft()
            if not f.done():
                f.set_result(None)       # hand the slot directly to the next waiter
                self.on_change()
                return
        self.free += 1
        self.on_change()


class Runtime:
    def __init__(self, max_concurrency: int, max_queue: int, retry_after_s: int = 1,
                 on_change: Optional[Callable] = None):
        self.max_concurrency = max_concurrency
        self.executor = ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="expertflow-engine")
        self.admission = Admission(max_concurrency, max_queue, retry_after_s, on_change)
        self.engine = None
        self.active: dict[str, threading.Event] = {}
        self.draining = False

    # -------------------------------------------------------------------------------------- admission
    async def admit(self, deadline: float, timeout_s: float) -> None:
        if self.draining:
            raise unavailable("server is shutting down", "shutting_down")
        if self.engine is None:
            raise unavailable("engine is not ready", "engine_not_ready")
        try:
            await self.admission.acquire(deadline - time.monotonic())
        except asyncio.TimeoutError:
            raise timeout_error(timeout_s) from None

    def cancel(self, rid: str) -> None:
        ev = self.active.get(rid)
        if ev is not None:
            ev.set()
        try:
            self.engine.cancel(rid)
        except Exception:  # noqa: BLE001
            log.exception("engine.cancel(%s) failed", rid)

    # -------------------------------------------------------------------------------------- blocking call
    async def call(self, fn: Callable[[], Any], rid: str, deadline: float, timeout_s: float,
                   disconnected: Optional[Callable] = None, cancellable: bool = True) -> Any:
        """Run ``fn`` on an engine thread. The caller must hold a slot from ``admit``; it is released when ``fn``
        returns (not when the caller gives up). Cancels the engine request on timeout or client disconnect."""
        loop = asyncio.get_running_loop()
        self.active[rid] = threading.Event()
        try:
            fut = loop.run_in_executor(self.executor, fn)
        except BaseException:
            self._done(rid)
            raise
        fut.add_done_callback(lambda _f: self._done(rid))
        watcher = asyncio.ensure_future(self._watch(disconnected, rid, fut)) if disconnected else None
        try:
            return await asyncio.wait_for(asyncio.shield(fut), max(deadline - time.monotonic(), 0.0))
        except asyncio.TimeoutError:
            if cancellable:
                self.cancel(rid)
            raise timeout_error(timeout_s) from None
        except asyncio.CancelledError:
            if cancellable:
                self.cancel(rid)
            raise
        finally:
            if watcher:
                watcher.cancel()

    def _done(self, rid: str) -> None:
        self.active.pop(rid, None)
        self.admission.release()

    async def _watch(self, disconnected, rid, fut):
        try:
            while not fut.done():
                if await disconnected():
                    log.info("client disconnected, cancelling %s", rid)
                    self.cancel(rid)
                    return
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass

    # -------------------------------------------------------------------------------------- streaming
    def start_stream(self, make_iter: Callable[[], Any], rid: str) -> asyncio.Queue:
        """The caller must hold a slot from ``admit``. Iterate ``make_iter()`` on an engine thread; items arrive as (kind, payload, t_monotonic) tuples with
        kind in {"event", "end", "error"}. The slot is released when the iterator is exhausted or closed."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        self.active[rid] = stop

        def put(item):
            try:
                loop.call_soon_threadsafe(q.put_nowait, item)
            except RuntimeError:     # loop closed during shutdown
                pass

        def pump():
            it = None
            try:
                it = make_iter()
                for ev in it:
                    put(("event", ev, time.monotonic()))
                    if stop.is_set():
                        break
            except BaseException as e:  # noqa: BLE001 (forwarded to the request)
                put(("error", e, time.monotonic()))
            else:
                put(("end", None, time.monotonic()))
            finally:
                close = getattr(it, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001
                        pass

        try:
            fut = loop.run_in_executor(self.executor, pump)
        except BaseException:
            self._done(rid)
            raise
        fut.add_done_callback(lambda _f: self._done(rid))
        return q

    # -------------------------------------------------------------------------------------- shutdown
    async def drain(self, timeout_s: float) -> None:
        self.draining = True
        end = time.monotonic() + timeout_s
        while (self.admission.running or self.admission.waiting) and time.monotonic() < end:
            await asyncio.sleep(0.05)
        left = list(self.active)
        if left:
            log.warning("drain timeout: cancelling %d in-flight request(s)", len(left))
            for rid in left:
                self.cancel(rid)
            end = time.monotonic() + 2.0
            while self.admission.running and time.monotonic() < end:
                await asyncio.sleep(0.05)
        self.executor.shutdown(wait=False, cancel_futures=True)
