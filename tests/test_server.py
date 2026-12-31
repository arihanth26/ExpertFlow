"""Inference server tests against the deterministic FakeEngine (CPU only, no model)."""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import threading
import time

import httpx
import pytest

pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")
from fastapi.testclient import TestClient  # noqa: E402

from expertflow.api_types import ConfigError, EngineConfig, GenerationConfig  # noqa: E402
from expertflow.server import ServerSettings, create_app  # noqa: E402
from expertflow.server.fake_engine import FAKE_MODEL, FakeEngine  # noqa: E402
from expertflow.server.metrics import ServerMetrics  # noqa: E402
from expertflow.server.runtime import Admission, Runtime, StopMatcher  # noqa: E402

M = FAKE_MODEL


def make(engine=None, **kw):
    eng = engine or FakeEngine(EngineConfig(model=M, device="cpu", max_seq_len=512))
    return eng, create_app(eng, ServerSettings(**kw))


@contextlib.contextmanager
def client(engine=None, **kw):
    eng, app = make(engine, **kw)
    with TestClient(app) as c:
        c.engine = eng
        yield c


@contextlib.contextmanager
def live(app, graceful=None):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on",
                                           timeout_graceful_shutdown=graceful))
    t = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    t.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started, "uvicorn did not start"
    try:
        yield f"http://127.0.0.1:{port}", server
    finally:
        server.should_exit = True
        t.join(15)
        sock.close()


def sse(text):
    return [line[len("data: "):] for line in text.splitlines() if line.startswith("data: ")]


def comp(**kw):
    d = dict(model=M, prompt="hello world foo", max_tokens=4, temperature=0)
    d.update(kw)
    return d


def chat(**kw):
    d = dict(model=M, messages=[{"role": "user", "content": "alpha beta"}], max_tokens=3, temperature=0)
    d.update(kw)
    return d


def wait_for(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


# ------------------------------------------------------------------------------------------------ basic endpoints
def test_health_ready_models():
    with client() as c:
        assert c.get("/health").json() == {"status": "ok"}
        r = c.get("/ready")
        assert r.status_code == 200 and r.json()["model"] == M
        r = c.get("/v1/models")
        assert r.json()["data"][0]["id"] == M and r.json()["object"] == "list"
        assert c.get(f"/v1/models/{M}").json()["id"] == M
        assert c.get("/v1/models/other").status_code == 404
        r = c.get("/nope")
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_completion_basic_and_usage():
    with client() as c:
        r = c.post("/v1/completions", json=comp())
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["object"] == "text_completion" and j["id"].startswith("cmpl-")
        assert j["choices"][0]["text"] == "hello world foo hello "
        assert j["choices"][0]["finish_reason"] == "length" and j["choices"][0]["index"] == 0
        assert j["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}


def test_completion_stop_and_seed():
    with client() as c:
        j = c.post("/v1/completions", json=comp(stop=["foo"], max_tokens=10)).json()
        assert j["choices"][0]["text"] == "hello world " and j["choices"][0]["finish_reason"] == "stop"
        a = c.post("/v1/completions", json=comp(temperature=0.8, seed=7, max_tokens=8)).json()
        b = c.post("/v1/completions", json=comp(temperature=0.8, seed=7, max_tokens=8)).json()
        assert a["choices"][0]["text"] == b["choices"][0]["text"]


def test_server_side_stop_when_engine_ignores_stop():
    class NoStop(FakeEngine):
        def stream(self, prompt, config=None, request_id=None):
            import dataclasses
            return super().stream(prompt, dataclasses.replace(config, stop=()), request_id)

    with client(NoStop(EngineConfig(model=M, device="cpu"))) as c:
        j = c.post("/v1/completions", json=comp(stop=["world f"], max_tokens=10)).json()
        assert j["choices"][0]["text"] == "hello " and j["choices"][0]["finish_reason"] == "stop"
        r = c.post("/v1/completions", json=comp(stop=["world f"], max_tokens=10, stream=True))
        text = "".join(json.loads(d)["choices"][0]["text"] for d in sse(r.text)[:-1])
        assert text == "hello "


def test_batch_prompts():
    with client() as c:
        j = c.post("/v1/completions", json=comp(prompt=["a b", "c d e"], max_tokens=2)).json()
        assert [ch["index"] for ch in j["choices"]] == [0, 1]
        assert [ch["text"] for ch in j["choices"]] == ["a b ", "c d "]
        assert j["usage"] == {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
        r = c.post("/v1/completions", json=comp(prompt=["x"] * 65))
        assert r.status_code == 400 and r.json()["error"]["param"] == "prompt"


def test_chat_basic():
    with client() as c:
        j = c.post("/v1/chat/completions", json=chat()).json()
        assert j["object"] == "chat.completion" and j["id"].startswith("chatcmpl-")
        assert j["choices"][0]["message"] == {"role": "assistant", "content": "alpha beta alpha "}
        assert j["usage"]["completion_tokens"] == 3 and j["usage"]["prompt_tokens"] == 4
        parts = [{"type": "text", "text": "alpha "}, {"type": "text", "text": "beta"}]
        j2 = c.post("/v1/chat/completions", json=chat(messages=[{"role": "user", "content": parts}])).json()
        assert j2["choices"][0]["message"]["content"] == "alpha beta alpha "
        j3 = c.post("/v1/chat/completions", json=chat(max_tokens=None, max_completion_tokens=2)).json()
        assert j3["usage"]["completion_tokens"] == 2


# ------------------------------------------------------------------------------------------------ streaming
def test_stream_completion_sse_format():
    with client() as c:
        r = c.post("/v1/completions", json=comp(stream=True, stream_options={"include_usage": True}))
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        assert r.text.endswith("data: [DONE]\n\n")
        ev = sse(r.text)
        assert ev[-1] == "[DONE]"
        chunks = [json.loads(e) for e in ev[:-1]]
        assert all(ch["object"] == "text_completion" for ch in chunks)
        assert len({ch["id"] for ch in chunks}) == 1
        usage = chunks[-1]
        assert usage["choices"] == [] and usage["usage"] == {"prompt_tokens": 3, "completion_tokens": 4,
                                                             "total_tokens": 7}
        body = chunks[:-1]
        assert all(ch["usage"] is None for ch in body)
        assert "".join(ch["choices"][0]["text"] for ch in body) == "hello world foo hello "
        assert body[-1]["choices"][0]["finish_reason"] == "length"
        assert all(ch["choices"][0]["finish_reason"] is None for ch in body[:-1])


def test_stream_chat_sse_format():
    with client() as c:
        r = c.post("/v1/chat/completions", json=chat(stream=True))
        ev = sse(r.text)
        assert ev[-1] == "[DONE]"
        chunks = [json.loads(e) for e in ev[:-1]]
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
        assert all(ch["object"] == "chat.completion.chunk" for ch in chunks)
        text = "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks)
        assert text == "alpha beta alpha "
        assert chunks[-1]["choices"][0]["finish_reason"] == "length" and chunks[-1]["choices"][0]["delta"] == {}
        assert "usage" not in chunks[0]


# ------------------------------------------------------------------------------------------------ validation
@pytest.mark.parametrize("path,body,status,param,code", [
    ("/v1/completions", {"prompt": "x"}, 400, "model", "invalid_value"),
    ("/v1/completions", comp(temperature=3), 400, "temperature", "invalid_value"),
    ("/v1/completions", comp(top_p=0), 400, "top_p", "invalid_value"),
    ("/v1/completions", comp(max_tokens=0), 400, "max_tokens", "invalid_value"),
    ("/v1/completions", comp(max_tokens=10_000), 400, "max_tokens", "invalid_value"),
    ("/v1/completions", comp(n=2), 400, "n", "unsupported_parameter"),
    ("/v1/completions", comp(logprobs=1), 400, "logprobs", "unsupported_parameter"),
    ("/v1/completions", comp(logprobs=0), 400, "logprobs", "unsupported_parameter"),
    ("/v1/completions", comp(echo=True), 400, "echo", "unsupported_parameter"),
    ("/v1/completions", comp(best_of=3), 400, "best_of", "unsupported_parameter"),
    ("/v1/completions", comp(presence_penalty=0.5), 400, "presence_penalty", "unsupported_parameter"),
    ("/v1/completions", comp(logit_bias={"1": 5}), 400, "logit_bias", "unsupported_parameter"),
    ("/v1/completions", comp(suffix="end"), 400, "suffix", "unsupported_parameter"),
    ("/v1/completions", comp(frobnicate=1), 400, "frobnicate", "unknown_parameter"),
    ("/v1/completions", comp(prompt=[1, 2, 3]), 400, "prompt", "unsupported_parameter"),
    ("/v1/completions", comp(prompt=[]), 400, "prompt", "invalid_value"),
    ("/v1/completions", comp(prompt=["a", "b"], stream=True), 400, "stream", "unsupported_parameter"),
    ("/v1/completions", comp(stop=["a", "b", "c", "d", "e"]), 400, "stop", "invalid_value"),
    ("/v1/completions", comp(stop=[""]), 400, "stop", "invalid_value"),
    ("/v1/completions", comp(stream_options={"include_usage": True}), 400, "stream_options", "invalid_value"),
    ("/v1/completions", comp(model="gpt-4"), 404, "model", "model_not_found"),
    ("/v1/chat/completions", chat(logprobs=True), 400, "logprobs", "unsupported_parameter"),
    ("/v1/chat/completions", chat(top_logprobs=2), 400, "top_logprobs", "unsupported_parameter"),
    ("/v1/chat/completions", chat(tools=[{"type": "function", "function": {"name": "f"}}]), 400, "tools",
     "unsupported_parameter"),
    ("/v1/chat/completions", chat(response_format={"type": "json_object"}), 400, "response_format",
     "unsupported_parameter"),
    ("/v1/chat/completions", chat(messages=[{"role": "tool", "content": "x", "tool_call_id": "1"}]), 400,
     "messages[0].role", "unsupported_parameter"),
    ("/v1/chat/completions", chat(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://x"}}]}]), 400, "messages[0].content[0].type",
     "unsupported_parameter"),
    ("/v1/chat/completions", chat(messages=[]), 400, "messages", "invalid_value"),
    ("/v1/chat/completions", chat(messages=[{"role": "wizard", "content": "x"}]), 400, "messages.0.role",
     "invalid_value"),
    ("/v1/chat/completions", chat(max_completion_tokens=3), 400, "max_completion_tokens", "invalid_value"),
])
def test_validation_errors(path, body, status, param, code):
    with client() as c:
        r = c.post(path, json=body)
        assert r.status_code == status, r.text
        err = r.json()["error"]
        assert err["param"] == param and err["code"] == code, err
        assert err["message"] and err["type"]


def test_neutral_values_accepted_and_bad_json():
    with client() as c:
        r = c.post("/v1/completions", json=comp(n=1, logprobs=None, echo=False, presence_penalty=0,
                                                frequency_penalty=0.0, best_of=1, user="u1", top_k=5))
        assert r.status_code == 200, r.text
        r = c.post("/v1/chat/completions", json=chat(n=1, logprobs=False, tools=[], response_format={"type": "text"}))
        assert r.status_code == 200, r.text
        r = c.post("/v1/completions", content=b"{not json", headers={"content-type": "application/json"})
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_json"
        r = c.post("/v1/completions", json=[1, 2])
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_body"


# ------------------------------------------------------------------------------------------------ auth and binding
def test_auth():
    with client(api_key="s3cret") as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 200
        r = c.post("/v1/completions", json=comp())
        assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
        assert r.headers["www-authenticate"] == "Bearer"
        assert c.post("/v1/completions", json=comp(), headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.get("/v1/models").status_code == 401
        assert c.get("/metrics").status_code == 401
        ok = {"Authorization": "Bearer s3cret"}
        assert c.post("/v1/completions", json=comp(), headers=ok).status_code == 200
        assert c.get("/metrics", headers=ok).status_code == 200


def test_bind_requires_auth(monkeypatch):
    monkeypatch.delenv("EXPERTFLOW_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        ServerSettings(host="0.0.0.0").resolve().check_bind()
    ServerSettings(host="0.0.0.0", api_key="k").resolve().check_bind()
    ServerSettings(host="0.0.0.0", insecure_no_auth=True).resolve().check_bind()
    for h in ("127.0.0.1", "localhost", "::1", "127.0.0.2"):
        ServerSettings(host=h).resolve().check_bind()
    monkeypatch.setenv("EXPERTFLOW_API_KEY", "fromenv")
    s = ServerSettings(host="10.0.0.1").resolve()
    s.check_bind()
    assert s.api_key == "fromenv"


def test_serve_refuses_public_bind_without_key(monkeypatch):
    from expertflow.server.serve import main
    monkeypatch.delenv("EXPERTFLOW_API_KEY", raising=False)
    assert main(["--fake", "--host", "0.0.0.0", "--port", "1"]) == 2
    assert main([]) == 2


# ------------------------------------------------------------------------------------------------ request ids
def test_request_ids():
    with client() as c:
        r = c.post("/v1/completions", json=comp(), headers={"x-request-id": "my-req-1"})
        assert r.headers["x-request-id"] == "my-req-1" and r.json()["id"] == "cmpl-my-req-1"
        r = c.post("/v1/completions", json=comp(), headers={"x-request-id": "bad id!"})
        rid = r.headers["x-request-id"]
        assert rid != "bad id!" and len(rid) == 32 and r.json()["id"] == "cmpl-" + rid
        r1, r2 = c.post("/v1/completions", json=comp()), c.post("/v1/completions", json=comp())
        assert r1.headers["x-request-id"] != r2.headers["x-request-id"]
        assert c.get("/health").headers["x-request-id"]
        r = c.post("/v1/completions", json=comp(n=3), headers={"x-request-id": "err-1"})
        assert r.headers["x-request-id"] == "err-1"


# ------------------------------------------------------------------------------------------------ engine variants
class ProtocolOnly:
    """Exposes only EngineProtocol (no count_tokens, no chat template)."""

    def __init__(self):
        self._e = FakeEngine(EngineConfig(model=M, device="cpu"))
        self.config = self._e.config

    def generate(self, prompts, config=None):
        return self._e.generate(prompts, config)

    def stream(self, prompt, config=None, request_id=None):
        return self._e.stream(prompt, config, request_id)

    def chat(self, messages, config=None):
        return self._e.chat(messages, config)

    def cancel(self, request_id):
        return self._e.cancel(request_id)

    def stats(self):
        return self._e.stats()

    def close(self):
        self._e.close()


def test_protocol_only_engine():
    with client(ProtocolOnly()) as c:
        j = c.post("/v1/completions", json=comp()).json()
        assert j["choices"][0]["text"] == "hello world foo hello " and j["usage"]["prompt_tokens"] == 3
        j = c.post("/v1/chat/completions", json=chat()).json()
        assert j["choices"][0]["message"]["content"] == "alpha beta alpha "
        r = c.post("/v1/chat/completions", json=chat(stream=True))
        assert r.status_code == 400 and r.json()["error"]["param"] == "stream"
        r = c.post("/v1/completions", json=comp(stream=True, stream_options={"include_usage": True}))
        assert r.status_code == 400 and r.json()["error"]["param"] == "stream_options.include_usage"
        r = c.post("/v1/completions", json=comp(stream=True))
        assert r.status_code == 200 and sse(r.text)[-1] == "[DONE]"


def test_engine_errors():
    with client(FakeEngine(EngineConfig(model=M, device="cpu"), fail_after=2)) as c:
        r = c.post("/v1/completions", json=comp())
        assert r.status_code == 500 and r.json()["error"]["code"] == "engine_error"
        r = c.post("/v1/completions", json=comp(stream=True))
        ev = sse(r.text)
        assert r.status_code == 200 and "[DONE]" not in ev
        assert json.loads(ev[-1])["error"]["code"] == "engine_error"
    with client(FakeEngine(EngineConfig(model=M, device="cpu"), fail_after=0)) as c:
        r = c.post("/v1/completions", json=comp(stream=True))
        assert r.status_code == 500 and r.json()["error"]["code"] == "engine_error"
        # the slot was released: a later request is admitted (fails again with 500, not 429/504)
        assert c.post("/v1/completions", json=comp()).status_code == 500


def test_lazy_engine_factory():
    gate = threading.Event()

    def factory():
        gate.wait(10)
        return FakeEngine(EngineConfig(model=M, device="cpu"))

    app = create_app(factory, ServerSettings(model_name=M))
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["status"] == "loading"
        r = c.post("/v1/completions", json=comp())
        assert r.status_code == 503 and r.json()["error"]["code"] == "engine_not_ready"
        gate.set()
        assert wait_for(lambda: c.get("/ready").status_code == 200)
        assert c.post("/v1/completions", json=comp()).status_code == 200

    def bad():
        raise RuntimeError("no weights")

    with TestClient(create_app(bad, ServerSettings(model_name=M))) as c:
        assert wait_for(lambda: c.get("/ready").json()["status"] == "error")
        r = c.post("/v1/completions", json=comp())
        assert r.status_code == 503 and r.json()["error"]["code"] == "engine_load_failed"


# ------------------------------------------------------------------------------------------------ concurrency
def _slow(delay=0.05, first=None):
    return FakeEngine(EngineConfig(model=M, device="cpu", max_seq_len=4096), token_delay_s=delay,
                      first_token_delay_s=first)


def test_backpressure_429():
    eng, app = make(_slow(0.05), max_concurrency=1, max_queue=0, retry_after_s=2)
    with live(app) as (url, _):
        res = {}
        t = threading.Thread(target=lambda: res.setdefault("a", httpx.post(url + "/v1/completions",
                                                                         json=comp(max_tokens=20), timeout=30)))
        t.start()
        assert wait_for(lambda: len(eng._active) == 1)
        r = httpx.post(url + "/v1/completions", json=comp(), timeout=30)
        assert r.status_code == 429 and r.headers["retry-after"] == "2"
        assert r.json()["error"]["code"] == "queue_full" and r.json()["error"]["type"] == "rate_limit_error"
        t.join()
        assert res["a"].status_code == 200
        m = httpx.get(url + "/metrics").text
        assert 'code="queue_full"' in m


def test_queue_waits_then_runs():
    eng, app = make(_slow(0.02), max_concurrency=1, max_queue=4)
    with live(app) as (url, _):
        out = []
        ts = [threading.Thread(target=lambda: out.append(httpx.post(url + "/v1/completions",
                                                                    json=comp(max_tokens=5), timeout=30)))
              for _ in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert [r.status_code for r in out] == [200] * 4
        assert eng.stats().requests_completed == 4


def test_timeout_504_non_stream_and_cancel():
    eng, app = make(_slow(0.1), request_timeout_s=0.4)
    with live(app) as (url, _):
        r = httpx.post(url + "/v1/completions", json=comp(max_tokens=100), headers={"x-request-id": "slow-1"},
                       timeout=30)
        assert r.status_code == 504 and r.json()["error"]["code"] == "request_timeout"
        assert "slow-1" in eng.cancel_calls
        assert wait_for(lambda: not eng._active)


def test_timeout_504_stream_before_first_token():
    eng, app = make(_slow(0.01, first=2.0), request_timeout_s=0.3)
    with live(app) as (url, _):
        r = httpx.post(url + "/v1/completions", json=comp(stream=True), headers={"x-request-id": "s-1"}, timeout=30)
        assert r.status_code == 504 and r.json()["error"]["code"] == "request_timeout"
        assert "s-1" in eng.cancel_calls


def test_timeout_mid_stream_sends_error_event():
    eng, app = make(_slow(0.2, first=0.0), request_timeout_s=0.5)
    with live(app) as (url, _):
        r = httpx.post(url + "/v1/completions", json=comp(stream=True, max_tokens=50), timeout=30)
        ev = sse(r.text)
        assert r.status_code == 200 and "[DONE]" not in ev
        assert json.loads(ev[0])["choices"][0]["text"] == "hello "
        assert json.loads(ev[-1])["error"]["code"] == "request_timeout"
        assert wait_for(lambda: not eng._active)


def test_stream_client_disconnect_cancels_engine():
    eng, app = make(_slow(0.05), max_concurrency=1, max_queue=0)
    with live(app) as (url, _):
        with httpx.Client(timeout=30) as hc:
            with hc.stream("POST", url + "/v1/completions", json=comp(stream=True, max_tokens=1000),
                           headers={"x-request-id": "gone-1"}) as r:
                n = 0
                for line in r.iter_lines():
                    if line.startswith("data: "):
                        n += 1
                    if n >= 3:
                        break
        assert wait_for(lambda: "gone-1" in eng.cancel_calls), eng.cancel_calls
        assert wait_for(lambda: not eng._active)
        # the slot came back: a new request is admitted rather than rejected with 429
        assert wait_for(lambda: httpx.post(url + "/v1/completions", json=comp(), timeout=30).status_code == 200)
        assert eng.stats().completion_tokens < 1000


def test_non_stream_client_disconnect_cancels_engine():
    eng, app = make(_slow(0.05))
    with live(app) as (url, _):
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(url + "/v1/completions", json=comp(max_tokens=1000), headers={"x-request-id": "gone-2"},
                       timeout=0.4)
        assert wait_for(lambda: "gone-2" in eng.cancel_calls), eng.cancel_calls
        assert wait_for(lambda: not eng._active)


def test_graceful_shutdown_drains_in_flight():
    eng, app = make(_slow(0.05), drain_timeout_s=10)
    with live(app) as (url, server):
        res = {}

        def go():
            res["r"] = httpx.post(url + "/v1/completions", json=comp(stream=True, max_tokens=15), timeout=30)

        t = threading.Thread(target=go)
        t.start()
        assert wait_for(lambda: len(eng._active) == 1)
        server.should_exit = True
        t.join(20)
    assert res["r"].status_code == 200 and sse(res["r"].text)[-1] == "[DONE]"
    assert eng._closed


def test_drain_timeout_cancels():
    eng = _slow(0.05)

    async def run():
        rt = Runtime(1, 0)
        rt.engine = eng
        await rt.admit(time.monotonic() + 30, 30)
        q = rt.start_stream(lambda: eng.stream("a b", GenerationConfig(max_new_tokens=10_000), "d-1"), "d-1")
        await q.get()
        t0 = time.monotonic()
        await rt.drain(0.2)
        return time.monotonic() - t0

    took = asyncio.run(run())
    assert "d-1" in eng.cancel_calls and took < 5
    assert wait_for(lambda: not eng._active)


# ------------------------------------------------------------------------------------------------ metrics
def test_metrics_exposition():
    with client() as c:
        c.post("/v1/completions", json=comp(stream=True))
        c.post("/v1/completions", json=comp())
        c.post("/v1/completions", json=comp(n=2))
        r = c.get("/metrics")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
        t = r.text
        for name in ("expertflow_requests_total", "expertflow_request_errors_total", "expertflow_requests_in_flight",
                     "expertflow_queue_depth", "expertflow_time_to_first_token_seconds_bucket",
                     "expertflow_inter_token_latency_seconds_count", "expertflow_e2e_latency_seconds_sum",
                     "expertflow_prompt_tokens_total", "expertflow_completion_tokens_total",
                     "expertflow_generation_tokens_per_second", "expertflow_engine_info",
                     "expertflow_engine_moe_imbalance_mean"):
            assert name in t, name
        assert 'expertflow_requests_total{endpoint="/v1/completions",status="200"} 2.0' in t
        assert 'code="unsupported_parameter"' in t
        assert "expertflow_completion_tokens_total 8.0" in t
        assert "expertflow_engine_moe_imbalance_mean NaN" in t   # FakeEngine does not measure it


def test_builtin_metrics_backend_parses():
    m = ServerMetrics(use_prometheus_client=False)
    assert m.backend == "builtin"
    m.requests.labels("/v1/completions", "200").inc()
    m.ttft.observe(0.03)
    m.itl.observe(0.004)
    m.e2e.labels("/v1/completions").observe(1.5)
    m.record_tokens(10)
    m.prompt_tokens.inc(3)
    m.engine_info.labels('a"b', "primary", "uniform").set(1)
    text = m.render().decode()
    assert 'expertflow_time_to_first_token_seconds_bucket{le="0.05"} 1.0' in text
    assert 'expertflow_time_to_first_token_seconds_bucket{le="+Inf"} 1.0' in text
    assert "expertflow_completion_tokens_total 10.0" in text
    parser = pytest.importorskip("prometheus_client.parser")
    fams = {f.name: f for f in parser.text_string_to_metric_families(text)}
    assert "expertflow_time_to_first_token_seconds" in fams
    assert any(n.startswith("expertflow_requests") for n in fams)
    ttft = fams["expertflow_time_to_first_token_seconds"]
    assert [s.value for s in ttft.samples if s.name.endswith("_count")] == [1.0]


# ------------------------------------------------------------------------------------------------ units
def test_stop_matcher():
    sm = StopMatcher(["END", "xyz"])
    assert sm.feed("hello E") == ("hello ", False)
    assert sm.feed("N") == ("", False)
    assert sm.feed("D tail") == ("", True)
    sm = StopMatcher(["END"])
    assert sm.feed("hello EN") == ("hello ", False)
    assert sm.feed("ough") == ("ENough", False)
    assert sm.flush() == ""
    assert StopMatcher([]).feed("anything") == ("anything", False)


def test_admission_fifo_and_queue_limit():
    async def run():
        a = Admission(1, 2)
        await a.acquire(1)
        order = []

        async def w(i):
            await a.acquire(5)
            order.append(i)
            await asyncio.sleep(0.01)
            a.release()

        ts = [asyncio.ensure_future(w(i)) for i in range(2)]
        await asyncio.sleep(0.01)
        assert a.waiting == 2
        from expertflow.server.errors import APIError
        with pytest.raises(APIError) as e:
            await a.acquire(1)
        assert e.value.status == 429
        a.release()
        await asyncio.gather(*ts)
        assert order == [0, 1] and a.running == 0 and a.free == 1
        # a waiter that times out leaves the queue
        await a.acquire(1)
        with pytest.raises(asyncio.TimeoutError):
            await a.acquire(0.05)
        assert a.waiting == 0
        a.release()
        assert a.free == 1

    asyncio.run(run())


# ------------------------------------------------------------------------------------------------ official client
def test_official_openai_client():
    openai = pytest.importorskip("openai")
    eng, app = make(_slow(0.0), api_key="k-123")
    with live(app) as (url, _):
        cl = openai.OpenAI(base_url=url + "/v1", api_key="k-123", max_retries=0)
        assert [m.id for m in cl.models.list()] == [M]
        r = cl.completions.create(model=M, prompt="hello world foo", max_tokens=4, temperature=0)
        assert r.choices[0].text == "hello world foo hello " and r.usage.total_tokens == 7
        r = cl.chat.completions.create(model=M, messages=[{"role": "user", "content": "alpha beta"}], max_tokens=3,
                                       temperature=0)
        assert r.choices[0].message.content == "alpha beta alpha " and r.choices[0].finish_reason == "length"
        chunks = list(cl.chat.completions.create(model=M, messages=[{"role": "user", "content": "alpha beta"}],
                                                 max_tokens=3, temperature=0, stream=True,
                                                 stream_options={"include_usage": True}))
        text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
        assert text == "alpha beta alpha " and chunks[-1].usage.completion_tokens == 3
        chunks = list(cl.completions.create(model=M, prompt="a b", max_tokens=2, temperature=0, stream=True))
        assert "".join(c.choices[0].text for c in chunks) == "a b "
        with pytest.raises(openai.BadRequestError) as e:
            cl.completions.create(model=M, prompt="x", n=2)
        body = e.value.body.get("error", e.value.body)
        assert body["param"] == "n" and body["code"] == "unsupported_parameter"
        with pytest.raises(openai.AuthenticationError):
            openai.OpenAI(base_url=url + "/v1", api_key="wrong", max_retries=0).models.list()
        with pytest.raises(openai.NotFoundError):
            cl.completions.create(model="gpt-4o", prompt="x")


def test_body_size_limit():
    with client(max_body_bytes=200) as c:
        r = c.post("/v1/completions", json=comp(prompt="x " * 200))
        assert r.status_code == 413 and r.json()["error"]["code"] == "body_too_large"
        assert c.post("/v1/completions", json=comp()).status_code == 200
