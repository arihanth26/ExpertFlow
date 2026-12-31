"""Integration: the OpenAI-compatible server (expertflow.server, separate workstream) over the real Engine with the
tiny random demo model on CPU. Skipped when the server package or fastapi is not installed."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")
server = pytest.importorskip("expertflow.server")

from sdk_helpers import DEMO, use_cache  # noqa: E402

from expertflow import Engine, GenerationConfig  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    use_cache(tmp_path_factory.mktemp("efcache"))
    from fastapi.testclient import TestClient
    from expertflow.server import ServerSettings, create_app
    eng = Engine.from_pretrained(DEMO, device="cpu", max_batch_size=4)
    app = create_app(eng, ServerSettings(model_name=DEMO, max_concurrency=4))
    with TestClient(app) as c:
        yield eng, c


def test_completion_matches_engine(client):
    eng, c = client
    want = eng.generate("Hello", GenerationConfig(max_new_tokens=6))
    r = c.post("/v1/completions", json=dict(model=DEMO, prompt="Hello", max_tokens=6, temperature=0))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["choices"][0]["text"] == want.text
    assert body["usage"]["completion_tokens"] == want.usage.completion_tokens
    assert body["usage"]["prompt_tokens"] == want.usage.prompt_tokens


def test_streaming_chat(client):
    eng, c = client
    msgs = [{"role": "user", "content": "Hi"}]
    want = eng.chat(msgs, GenerationConfig(max_new_tokens=5))
    with c.stream("POST", "/v1/chat/completions", json=dict(model=DEMO, messages=msgs, max_tokens=5, temperature=0,
                                                            stream=True)) as r:
        assert r.status_code == 200
        text = ""
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                ch = json.loads(line[6:])["choices"]
                if ch:
                    text += ch[0].get("delta", {}).get("content") or ""
    assert text == want.text


def test_models_and_ready(client):
    _, c = client
    assert c.get("/ready").status_code == 200
    assert any(m["id"] == DEMO for m in c.get("/v1/models").json()["data"])
