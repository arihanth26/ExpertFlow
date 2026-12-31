"""FastAPI application: an OpenAI-compatible subset over an ``EngineProtocol`` engine.

See docs/server.md for the exact supported subset. Everything outside it is rejected with a structured 400 error that
names the parameter; nothing is silently ignored except the ``user`` field, which carries no generation semantics.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Callable, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..api_types import (ConfigError, EngineClosedError, EngineProtocol, GenerationConfig, UnsupportedModelError)
from . import errors as E
from .metrics import CONTENT_TYPE, ServerMetrics
from .protocol import ChatRequest, CompletionRequest, generation_config, parse_chat, parse_completion
from .runtime import EngineAdapter, Runtime, StopMatcher
from .settings import ServerSettings

log = logging.getLogger("expertflow.server")
_RID_OK = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")
ENDPOINTS = {"/health", "/ready", "/metrics", "/v1/models", "/v1/completions", "/v1/chat/completions"}
EngineOrFactory = Union[EngineProtocol, Callable[[], EngineProtocol]]

try:
    from importlib.metadata import version as _pkg_version
    __version__ = _pkg_version("expertflow")
except Exception:  # noqa: BLE001
    __version__ = "0.1.0"


class _ClientGone(Exception):
    pass


class RequestContextMiddleware:
    """Pure ASGI middleware (keeps streaming and disconnect detection intact).

    Assigns the request id (honours a well-formed ``x-request-id`` header, else generates one), records the arrival
    time, echoes ``x-request-id`` on the response and counts responses by endpoint and status."""

    def __init__(self, app, metrics: ServerMetrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = None
        for k, v in scope.get("headers", []):
            if k == b"x-request-id":
                cand = v.decode("latin-1").strip()
                rid = cand if _RID_OK.match(cand) else None
                break
        rid = rid or uuid.uuid4().hex
        st = scope.setdefault("state", {})
        st["request_id"] = rid
        st["arrival"] = time.monotonic()
        path = scope.get("path", "")
        endpoint = path if path in ENDPOINTS else ("/v1/models" if path.startswith("/v1/models/") else "other")

        async def send_wrapper(msg):
            if msg["type"] == "http.response.start":
                headers = list(msg.get("headers", []))
                headers.append((b"x-request-id", rid.encode()))
                msg = dict(msg, headers=headers)
                self.metrics.requests.labels(endpoint, str(msg["status"])).inc()
            await send(msg)

        await self.app(scope, receive, send_wrapper)


class _State:
    def __init__(self, settings: ServerSettings):
        self.settings = settings
        self.engine: Optional[EngineProtocol] = None
        self.adapter: Optional[EngineAdapter] = None
        self.load_error: Optional[str] = None
        self.loading = False
        self.created = int(time.time())

    def model_name(self) -> Optional[str]:
        if self.settings.model_name:
            return self.settings.model_name
        return self.engine.config.model if self.engine is not None else None


def _is_engine(obj) -> bool:
    return hasattr(obj, "stream") and hasattr(obj, "generate")


def create_app(engine: EngineOrFactory, settings: Optional[ServerSettings] = None) -> FastAPI:
    """Build the server app.

    Args:
        engine: an engine implementing ``EngineProtocol``, or a zero-argument factory returning one. A factory is
            called on a background thread at startup; ``/health`` answers while it loads and ``/ready`` returns 503
            until it finishes.
        settings: ``ServerSettings``; ``EXPERTFLOW_API_KEY`` is applied when ``api_key`` is unset.
    """
    settings = (settings or ServerSettings()).resolve()
    S = _State(settings)
    metrics = ServerMetrics(engine_stats=None)
    runtime = Runtime(settings.max_concurrency, settings.max_queue, settings.retry_after_s,
                      on_change=lambda: _gauges())

    def _gauges():
        metrics.in_flight.set(runtime.admission.running)
        metrics.queue_depth.set(runtime.admission.waiting)

    def _install(eng):
        S.engine = eng
        S.adapter = EngineAdapter(eng)
        runtime.engine = eng

    def _load(factory):
        try:
            eng = factory()
            if not _is_engine(eng):
                raise TypeError(f"engine factory returned {type(eng).__name__}, not an engine")
            _install(eng)
            log.info("engine ready: %s", S.model_name())
        except Exception as e:  # noqa: BLE001
            log.exception("engine failed to load")
            S.load_error = f"{type(e).__name__}: {e}"
        finally:
            S.loading = False

    @asynccontextmanager
    async def lifespan(app):
        if _is_engine(engine):
            _install(engine)
        else:
            S.loading = True
            threading.Thread(target=_load, args=(engine,), name="expertflow-engine-load", daemon=True).start()
        try:
            yield
        finally:
            await runtime.drain(settings.drain_timeout_s)
            if settings.close_engine_on_shutdown and S.engine is not None:
                try:
                    await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, S.engine.close), 10)
                except Exception:  # noqa: BLE001
                    log.exception("engine.close failed")

    app = FastAPI(title="ExpertFlow inference server", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.runtime = runtime
    app.state.server_state = S
    app.add_middleware(RequestContextMiddleware, metrics=metrics)

    # ------------------------------------------------------------------------------------------ error handling
    def _endpoint(request: Request) -> str:
        p = request.url.path
        return p if p in ENDPOINTS else "other"

    def _err_response(request: Request, err: E.APIError) -> JSONResponse:
        metrics.errors.labels(_endpoint(request), err.code or str(err.status)).inc()
        if err.status >= 500:
            log.warning("request %s failed: %s %s", request.scope.get("state", {}).get("request_id"), err.status,
                        err.message)
        return JSONResponse(err.body(), status_code=err.status, headers=err.headers)

    @app.exception_handler(E.APIError)
    async def _api_error(request: Request, err: E.APIError):
        return _err_response(request, err)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, str(exc.status_code))
        return _err_response(request, E.APIError(exc.status_code, str(exc.detail), "invalid_request_error", None,
                                                 code))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return _err_response(request, E.internal("internal server error"))

    # ------------------------------------------------------------------------------------------ helpers
    def _rid(request: Request) -> str:
        return request.scope["state"]["request_id"]

    def _arrival(request: Request) -> float:
        return request.scope["state"]["arrival"]

    def _auth(request: Request):
        key = settings.api_key
        if not key:
            return
        h = request.headers.get("authorization", "")
        scheme, _, token = h.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip().encode(), key.encode()):
            raise E.auth_error()

    def _engine() -> EngineProtocol:
        if S.engine is None:
            if S.load_error:
                raise E.unavailable(f"engine failed to load: {S.load_error}", "engine_load_failed")
            raise E.unavailable("engine is still loading", "engine_not_ready")
        if runtime.draining:
            raise E.unavailable("server is shutting down", "shutting_down")
        return S.engine

    def _check_model(name: str):
        served = S.model_name()
        if name != served:
            raise E.model_not_found(name)

    async def _body(request: Request) -> Any:
        limit = settings.max_body_bytes
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > limit:
            raise E.APIError(413, f"request body exceeds {limit} bytes", "invalid_request_error", None,
                             "body_too_large")
        buf = bytearray()
        async for part in request.stream():
            buf += part
            if len(buf) > limit:
                raise E.APIError(413, f"request body exceeds {limit} bytes", "invalid_request_error", None,
                                 "body_too_large")
        raw = bytes(buf)
        try:
            return json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise E.invalid("request body is not valid JSON", None, "invalid_json") from None

    def _engine_exc(e: BaseException) -> E.APIError:
        if isinstance(e, E.APIError):
            return e
        if isinstance(e, (ConfigError, UnsupportedModelError, ValueError)):
            return E.invalid(str(e), None, "invalid_generation_config")
        if isinstance(e, EngineClosedError):
            return E.unavailable("engine is closed", "engine_closed")
        log.error("engine error", exc_info=(type(e), e, e.__traceback__))
        return E.internal(f"engine error ({type(e).__name__})")

    def _map_finish(reason: Optional[str]) -> str:
        if reason in ("stop", "length"):
            return reason
        if reason == "cancelled":
            raise E.unavailable("request was cancelled by the server (shutdown or engine cancel)", "cancelled")
        if reason == "error":
            raise E.internal("engine reported an error for this request")
        return "stop"

    def _observe(endpoint: str, arrival: float, times: Optional[list], end: float, n_prompt: Optional[int],
                 n_out: int, ttft_s: Optional[float] = None):
        if times:
            metrics.ttft.observe(times[0] - arrival)
            for a, b in zip(times, times[1:]):
                metrics.itl.observe(b - a)
        elif ttft_s is not None:
            metrics.ttft.observe(ttft_s)
        metrics.e2e.labels(endpoint).observe(end - arrival)
        if n_prompt:
            metrics.prompt_tokens.inc(n_prompt)
        metrics.record_tokens(n_out)

    def _usage(p: Optional[int], c: int) -> dict:
        p = int(p or 0)
        return {"prompt_tokens": p, "completion_tokens": int(c), "total_tokens": p + int(c)}

    def _deadline(request: Request) -> float:
        return _arrival(request) + settings.request_timeout_s

    async def _admit(request: Request):
        await runtime.admit(_deadline(request), settings.request_timeout_s)
        metrics.queue_wait.observe(time.monotonic() - _arrival(request))

    # ------------------------------------------------------------------------------------------ engine work (thread)
    def _collect(eng, adapter, prompt: str, cfg: GenerationConfig, rid: str) -> dict:
        """Single prompt via engine.stream (cancellable, per-token timing) when prompt tokens can be counted,
        else via engine.generate (usage from the engine's Response)."""
        if adapter.can_count_tokens:
            n_prompt = adapter.count_tokens(prompt)
            sm = StopMatcher(cfg.stop)
            parts, times, n, finish = [], [], 0, None
            stop_flag = runtime.active.get(rid)
            it = eng.stream(prompt, cfg, request_id=rid)
            try:
                for ev in it:
                    t = time.monotonic()
                    if ev.token_id is not None and ev.token_id >= 0:
                        n += 1
                        times.append(t)
                    out, hit = sm.feed(ev.text or "")
                    parts.append(out)
                    if hit:
                        finish = "stop"
                        eng.cancel(rid)
                        break
                    if ev.finished:
                        finish = ev.finish_reason or ("length" if n >= cfg.max_new_tokens else "stop")
                        break
                    if stop_flag is not None and stop_flag.is_set():
                        finish = "cancelled"
                        break
            finally:
                close = getattr(it, "close", None)
                if callable(close):
                    close()
            if finish is None:
                finish = "length" if n >= cfg.max_new_tokens else "stop"
            if finish != "stop" or not sm.stops:
                parts.append(sm.flush())
            return dict(text="".join(parts), finish=finish, prompt_tokens=n_prompt, completion_tokens=n,
                        times=times, ttft_s=None)
        kw = {"request_id": rid} if adapter.generate_takes_request_id else {}
        r = eng.generate(prompt, cfg, **kw)
        return _from_response(r, cfg)

    def _from_response(r, cfg: GenerationConfig) -> dict:
        text, finish = r.text, r.finish_reason
        sm = StopMatcher(cfg.stop)
        out, hit = sm.feed(text)
        if hit:
            text, finish = out, "stop"
        return dict(text=text, finish=finish, prompt_tokens=r.usage.prompt_tokens,
                    completion_tokens=r.usage.completion_tokens, times=None, ttft_s=r.ttft_s)

    # ------------------------------------------------------------------------------------------ streaming
    async def _next_item(q: asyncio.Queue, deadline: float, request: Optional[Request]):
        """Next pump item; polls for client disconnect while waiting (before the response has started)."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            try:
                return await asyncio.wait_for(q.get(), min(remaining, 0.25) if request is not None else remaining)
            except asyncio.TimeoutError:
                if request is not None and await request.is_disconnected():
                    raise _ClientGone from None

    def _sse(obj) -> str:
        return "data: " + json.dumps(obj, separators=(",", ":")) + "\n\n"

    async def _stream_response(request: Request, kind: str, prompt: str, cfg: GenerationConfig,
                               include_usage: bool, model: str) -> Response:
        eng, adapter = S.engine, S.adapter
        rid, arrival, deadline = _rid(request), _arrival(request), _deadline(request)
        endpoint = _endpoint(request)
        n_prompt = adapter.count_tokens(prompt) if include_usage or adapter.can_count_tokens else None
        await _admit(request)
        q = runtime.start_stream(lambda: eng.stream(prompt, cfg, request_id=rid), rid)
        try:
            first = await _next_item(q, deadline, request)
        except asyncio.TimeoutError:
            runtime.cancel(rid)
            raise E.timeout_error(settings.request_timeout_s) from None
        except _ClientGone:
            runtime.cancel(rid)
            metrics.errors.labels(endpoint, "client_disconnected").inc()
            return Response(status_code=499)
        except BaseException:
            runtime.cancel(rid)
            raise
        if first[0] == "error":
            raise _engine_exc(first[1])

        cid = ("chatcmpl-" if kind == "chat" else "cmpl-") + rid
        created = int(time.time())
        obj = "chat.completion.chunk" if kind == "chat" else "text_completion"

        def chunk(text: Optional[str], finish: Optional[str] = None, role: bool = False) -> str:
            if kind == "chat":
                delta = {}
                if role:
                    delta["role"] = "assistant"
                if text is not None:
                    delta["content"] = text
                choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": text or "", "logprobs": None, "finish_reason": finish}
            c = {"id": cid, "object": obj, "created": created, "model": model, "choices": [choice]}
            if include_usage:
                c["usage"] = None
            return _sse(c)

        def error_event(err: E.APIError) -> str:
            metrics.errors.labels(endpoint, err.code or str(err.status)).inc()
            return _sse(err.body())

        async def gen():
            sm = StopMatcher(cfg.stop)
            times: list = []
            n, finish, ended = 0, None, False
            try:
                if kind == "chat":
                    yield chunk("", role=True)
                item = first
                while True:
                    k, payload, t = item
                    if k == "event":
                        ev = payload
                        if ev.token_id is not None and ev.token_id >= 0:
                            n += 1
                            times.append(t)
                        out, hit = sm.feed(ev.text or "")
                        if out:
                            yield chunk(out)
                        if hit:
                            finish = "stop"
                            break
                        if ev.finished:
                            finish = ev.finish_reason or ("length" if n >= cfg.max_new_tokens else "stop")
                            break
                    elif k == "end":
                        ended = True
                        finish = "length" if n >= cfg.max_new_tokens else "stop"
                        break
                    else:
                        ended = True
                        yield error_event(_engine_exc(payload))
                        return
                    try:
                        item = await _next_item(q, deadline, None)
                    except asyncio.TimeoutError:
                        runtime.cancel(rid)
                        yield error_event(E.timeout_error(settings.request_timeout_s))
                        return
                if finish != "stop" or not sm.stops:
                    tail = sm.flush()
                    if tail:
                        yield chunk(tail)
                try:
                    finish = _map_finish(finish)
                except E.APIError as err:
                    yield error_event(err)
                    return
                yield chunk(None if kind == "chat" else "", finish)
                if include_usage:
                    yield _sse({"id": cid, "object": obj, "created": created, "model": model, "choices": [],
                                "usage": _usage(n_prompt, n)})
                yield "data: [DONE]\n\n"
            finally:
                if not ended:
                    runtime.cancel(rid)      # client disconnect, stop sequence hit or timeout: stop the engine
                _observe(endpoint, arrival, times, time.monotonic(), n_prompt, n)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------------------------------ non-streaming
    async def _run(request: Request, fn: Callable[[], Any], cancellable: bool = True):
        await _admit(request)
        try:
            return await runtime.call(fn, _rid(request), _deadline(request), settings.request_timeout_s,
                                      disconnected=request.is_disconnected, cancellable=cancellable)
        except E.APIError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            raise _engine_exc(e) from None

    # ------------------------------------------------------------------------------------------ routes
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        if runtime.draining:
            return JSONResponse({"status": "draining"}, status_code=503)
        if S.engine is not None:
            return {"status": "ready", "model": S.model_name()}
        if S.load_error:
            return JSONResponse({"status": "error", "error": S.load_error}, status_code=503)
        return JSONResponse({"status": "loading"}, status_code=503)

    @app.get("/metrics")
    async def metrics_endpoint(request: Request):
        if settings.metrics_require_auth:
            _auth(request)
        if S.engine is not None:
            try:
                st = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, S.engine.stats), 2.0)
                metrics.update_engine(st, S.model_name() or "")
            except Exception:  # noqa: BLE001
                log.warning("engine.stats() failed or timed out during scrape")
        _gauges()
        return Response(metrics.render(), media_type=CONTENT_TYPE)

    def _model_card():
        return {"id": S.model_name(), "object": "model", "created": S.created, "owned_by": "expertflow"}

    @app.get("/v1/models")
    async def models(request: Request):
        _auth(request)
        _engine()
        return {"object": "list", "data": [_model_card()]}

    @app.get("/v1/models/{model_id:path}")
    async def model(request: Request, model_id: str):
        _auth(request)
        _engine()
        _check_model(model_id)
        return _model_card()

    @app.post("/v1/completions")
    async def completions(request: Request):
        _auth(request)
        req: CompletionRequest = parse_completion(await _body(request))
        eng = _engine()
        _check_model(req.model)
        cfg = generation_config(req, settings.default_max_tokens, getattr(eng.config, "max_seq_len", None))
        prompts = [req.prompt] if isinstance(req.prompt, str) else list(req.prompt)
        if len(prompts) > settings.max_prompts_per_request:
            raise E.invalid(f"at most {settings.max_prompts_per_request} prompts per request", "prompt")
        include_usage = bool(req.stream_options and req.stream_options.include_usage)
        if req.stream:
            if len(prompts) > 1:
                raise E.unsupported("stream", "streaming is supported for a single prompt only")
            if include_usage and not S.adapter.can_count_tokens:
                raise E.unsupported("stream_options.include_usage", "the engine does not expose token counting")
            return await _stream_response(request, "completion", prompts[0], cfg, include_usage, S.model_name())
        rid, arrival = _rid(request), _arrival(request)
        adapter = S.adapter
        if len(prompts) == 1:
            results = [await _run(request, lambda: _collect(eng, adapter, prompts[0], cfg, rid))]
        else:
            resps = await _run(request, lambda: eng.generate(prompts, cfg), cancellable=False)
            results = [_from_response(r, cfg) for r in resps]
        choices = []
        for i, r in enumerate(results):
            choices.append({"index": i, "text": r["text"], "logprobs": None, "finish_reason": _map_finish(r["finish"])})
        now = time.monotonic()
        for r in results:
            _observe("/v1/completions", arrival, r["times"], now, r["prompt_tokens"], r["completion_tokens"],
                     r["ttft_s"])
        return JSONResponse({
            "id": "cmpl-" + rid, "object": "text_completion", "created": int(time.time()), "model": S.model_name(),
            "choices": choices,
            "usage": _usage(sum(r["prompt_tokens"] or 0 for r in results),
                            sum(r["completion_tokens"] for r in results))})

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        _auth(request)
        req: ChatRequest = parse_chat(await _body(request))
        eng = _engine()
        _check_model(req.model)
        cfg = generation_config(req, settings.default_max_tokens, getattr(eng.config, "max_seq_len", None))
        messages = [m.plain() for m in req.messages]
        adapter = S.adapter
        include_usage = bool(req.stream_options and req.stream_options.include_usage)
        prompt = None
        if adapter.can_render_chat:
            try:
                prompt = adapter.render_chat(messages)
            except Exception as e:  # noqa: BLE001 (template errors, e.g. unsupported role order)
                raise E.invalid(f"chat template rejected the messages: {e}", "messages") from None
        if req.stream:
            if prompt is None:
                raise E.unsupported("stream", "the engine exposes no chat template, so chat streaming is unavailable")
            if include_usage and not adapter.can_count_tokens:
                raise E.unsupported("stream_options.include_usage", "the engine does not expose token counting")
            return await _stream_response(request, "chat", prompt, cfg, include_usage, S.model_name())
        rid, arrival = _rid(request), _arrival(request)
        if prompt is not None:
            r = await _run(request, lambda: _collect(eng, adapter, prompt, cfg, rid))
        else:
            r = _from_response(await _run(request, lambda: eng.chat(messages, cfg), cancellable=False), cfg)
        finish = _map_finish(r["finish"])
        _observe("/v1/chat/completions", arrival, r["times"], time.monotonic(), r["prompt_tokens"],
                 r["completion_tokens"], r["ttft_s"])
        return JSONResponse({
            "id": "chatcmpl-" + rid, "object": "chat.completion", "created": int(time.time()),
            "model": S.model_name(),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": r["text"]}, "logprobs": None,
                         "finish_reason": finish}],
            "usage": _usage(r["prompt_tokens"], r["completion_tokens"])})

    return app
