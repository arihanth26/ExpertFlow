"""External-baseline harness tests (CPU): the HTTP load generator against a fake server that streams exactly like
vLLM's OpenAI server, engine labels and engine info in exports, rescoring, cross-engine checks, the ignore_eos
extension on the ExpertFlow server, new workload traces and the stock Transformers reference engine."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import random

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402

from expertflow.bench import main  # noqa: E402
from expertflow.bench import workload as W  # noqa: E402
from expertflow.bench.crosscheck import crosscheck  # noqa: E402
from expertflow.bench.crosscheck import main as cc_main  # noqa: E402
from expertflow.bench.http_load import request_body  # noqa: E402
from expertflow.bench.rescore import main as rescore_main  # noqa: E402
from expertflow.bench.stats import request_metrics  # noqa: E402

M = "Qwen/Qwen3-30B-A3B-Instruct-2507"
NATURAL_STOP = 3          # without ignore_eos the fake model "emits EOS" after this many tokens


def fake_vllm(bodies: list, *, prompt_offset: int = 0, continuous_usage: bool = False, special_tail: int = 0,
              fail_idx: tuple = (), bad_request: bool = False):
    """A FastAPI app emitting vLLM 0.x OpenAI streaming output: content chunks with ``usage`` omitted, a finish
    chunk, then (with stream_options.include_usage) a ``choices: []`` usage chunk, then ``[DONE]``. Chat streams start
    with a role chunk whose content is "". ``special_tail`` trailing tokens decode to "" (special tokens), as with
    ignore_eos after an end-of-sequence token."""
    app = FastAPI()

    def sse(o):
        return "data: " + json.dumps(o, separators=(",", ":")) + "\n\n"

    async def handle(request: Request, chat: bool):
        b = await request.json()
        bodies.append(b)
        if bad_request:
            return JSONResponse({"error": {"message": "bad", "type": "BadRequestError", "param": None, "code": 400}},
                                status_code=400)
        text = " ".join(m["content"] for m in b["messages"]) if chat else b["prompt"]
        n_prompt = len(text.split()) + (5 if chat else 0) + prompt_offset
        n = b["max_tokens"] if b.get("ignore_eos") else min(NATURAL_STOP, b["max_tokens"])
        include_usage = bool((b.get("stream_options") or {}).get("include_usage"))
        obj = "chat.completion.chunk" if chat else "text_completion"
        fail = any(w in text for w in fail_idx)

        def chunk(content, finish=None, k=0, role=False):
            if chat:
                delta = {"role": "assistant", "content": ""} if role else {"content": content}
                ch = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
            else:
                ch = {"index": 0, "text": content, "logprobs": None, "finish_reason": finish, "stop_reason": None}
            c = {"id": "cmpl-fake", "object": obj, "created": 1, "model": b["model"], "choices": [ch]}
            if continuous_usage and include_usage:
                c["usage"] = {"prompt_tokens": n_prompt, "total_tokens": n_prompt + k, "completion_tokens": k}
            return sse(c)

        async def gen():
            if chat:
                yield chunk("", role=True)
            for k in range(1, n + 1):
                if fail and k == 2:
                    yield sse({"error": {"message": "engine died", "type": "InternalServerError", "param": None,
                                         "code": 500}})
                    yield "data: [DONE]\n\n"
                    return
                last = k == n
                content = "" if k > n - special_tail else f" t{k}"
                yield chunk(content, ("length" if b.get("ignore_eos") or n == b["max_tokens"] else "stop")
                            if last else None, k)
            if include_usage:
                yield sse({"id": "cmpl-fake", "object": obj, "created": 1, "model": b["model"], "choices": [],
                           "usage": {"prompt_tokens": n_prompt, "total_tokens": n_prompt + n, "completion_tokens": n}})
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await handle(request, False)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await handle(request, True)

    @app.get("/health")
    async def health():
        return {}

    return app


@contextlib.contextmanager
def serving(app):
    from test_server import live  # noqa: PLC0415
    with live(app) as (url, _):
        yield url


def run_bench(url, out, *extra, engine="vllm-fake", n=8, endpoint="chat"):
    argv = ["http", "--url", url, "--model", M, "--endpoint", endpoint, "--num-requests", str(n), "--concurrency", "2",
            "--output-len", "6", "--warmup", "1", "--ignore-eos", "--engine-label", engine, "--out", str(out), *extra]
    assert main(argv) == 0
    return json.loads(out.with_suffix(".json").read_text())


# ------------------------------------------------------------------------------------------------ request body
def test_request_body_fields():
    it = W.Item(3, prompt="hello there", max_tokens=17)
    b = request_body(M, it, chat=True, temperature=0.0, seed=10, include_usage=True, ignore_eos=True)
    assert b == {"model": M, "max_tokens": 17, "temperature": 0.0, "stream": True,
                 "stream_options": {"include_usage": True}, "seed": 13, "ignore_eos": True,
                 "messages": [{"role": "user", "content": "hello there"}]}
    b = request_body(M, it, chat=False)
    assert "ignore_eos" not in b and b["prompt"] == "hello there" and "messages" not in b


# ------------------------------------------------------------------------------------------------ vLLM format
@pytest.mark.parametrize("endpoint", ["chat", "completions"])
def test_vllm_format_records_and_rescore(tmp_path, endpoint):
    bodies: list = []
    info = tmp_path / "engine.json"
    info.write_text(json.dumps({"engine": "vllm", "version": "0.0-test", "gpu_name": "none", "gpu_count": 1,
                                "dtype": "bfloat16", "model_revision": "abc"}))
    with serving(fake_vllm(bodies)) as url:
        d = run_bench(url, tmp_path / endpoint, "--engine-info", str(info), endpoint=endpoint)
    measured = bodies[1:]                                   # first request is the warmup
    assert len(measured) == 8
    for b in measured:
        assert b["model"] == M and b["max_tokens"] == 6 and b["temperature"] == 0.0 and b["stream"] is True
        assert b["stream_options"] == {"include_usage": True} and b["ignore_eos"] is True
        assert ("messages" in b) == (endpoint == "chat")
    m = d["manifest"]
    assert m["engine"] == "vllm-fake" and m["engine_info"]["version"] == "0.0-test"
    assert m["generation"]["ignore_eos"] is True and m["workload"]["ignore_eos"] is True
    run = d["runs"][0]
    assert run["label"] == "vllm-fake"
    s = run["summary"]
    assert s["completed"] == 8 and s["output_tokens"] == 48 and s["tokens_from_chunks"] is False
    assert s["budget_mismatch"] == 0 and s["chunks_per_token"] == pytest.approx(1.0)
    for r in run["records"]:
        assert r["usage"] and r["done"] and r["finish"] == "length" and r["n_out"] == r["max_tokens"] == 6
        assert r["n_prompt"] is not None and r["chunks"] == 6
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rescore_main([str(tmp_path / f"{endpoint}.json"), "--target", "250,25", "--target", "500,50",
                      "--target", "1000,100"])
    rows = list(csv.DictReader(io.StringIO(buf.getvalue())))
    assert len(rows) == 3 and {r["engine"] for r in rows} == {"vllm-fake"}
    assert [r["target_ttft_ms"] for r in rows] == ["250.0", "500.0", "1000.0"]
    assert all(r["completed"] == "8" and r["failed"] == "0" and "tpot_end_ms.p50" in r for r in rows)


def test_without_ignore_eos_lengths_differ(tmp_path):
    bodies: list = []
    with serving(fake_vllm(bodies)) as url:
        assert main(["http", "--url", url, "--model", M, "--endpoint", "chat", "--num-requests", "4",
                     "--output-len", "6", "--warmup", "0", "--out", str(tmp_path / "e")]) == 0
    d = json.loads((tmp_path / "e.json").read_text())
    assert all("ignore_eos" not in b for b in bodies)
    recs = d["runs"][0]["records"]
    assert all(r["n_out"] == NATURAL_STOP and r["finish"] == "stop" for r in recs)
    assert d["manifest"]["engine"] == "http" and "budget_mismatch" not in d["runs"][0]["summary"]


def test_continuous_usage_special_tail_and_errors(tmp_path):
    bodies: list = []
    with serving(fake_vllm(bodies, continuous_usage=True, special_tail=2)) as url:
        d = run_bench(url, tmp_path / "c")
    for r in d["runs"][0]["records"]:
        assert r["n_out"] == 6 and r["chunks"] == 4        # last two tokens decode to "" and send no content
        m = request_metrics(r)
        # TPOT over content chunks spans only 4 tokens; TPOT_end is timed to the end of the stream
        assert m["tpot_end_ms"] >= m["tpot_ms"] > 0
    assert d["runs"][0]["summary"]["chunks_per_token"] == pytest.approx(4 / 6)
    # an error event in the stream (vLLM format) followed by [DONE] is a failure, not a success
    with serving(fake_vllm([], fail_idx=("Fibonacci",))) as url:
        d = run_bench(url, tmp_path / "f", "--workload", "fixed", n=4)
    errs = [r["error"] for r in d["runs"][0]["records"]]
    assert errs[1].startswith("stream error 500") and sum(e is not None for e in errs) == 1
    with serving(fake_vllm([], bad_request=True)) as url:
        d = run_bench(url, tmp_path / "b", n=2)
    assert d["runs"][0]["summary"]["failed"] == 2 and list(d["runs"][0]["summary"]["errors"]) == ["HTTP 400 400"]


def test_engine_label_validation(tmp_path):
    with pytest.raises(SystemExit):
        main(["http", "--url", "http://127.0.0.1:9", "--model", M, "--engine-label", "bad label/x", "--num-requests",
              "1", "--warmup", "0"])


# ------------------------------------------------------------------------------------------------ crosscheck
def test_crosscheck(tmp_path):
    info = {"gpu_name": "G", "gpu_count": 1, "dtype": "bfloat16", "model_revision": "r", "tokenizer_sha256": "t"}
    (tmp_path / "i.json").write_text(json.dumps(info))
    with serving(fake_vllm([])) as url:
        run_bench(url, tmp_path / "a", "--engine-info", str(tmp_path / "i.json"), engine="a")
    with serving(fake_vllm([])) as url:
        run_bench(url, tmp_path / "b", "--engine-info", str(tmp_path / "i.json"), engine="b")
    with serving(fake_vllm([], prompt_offset=1)) as url:
        run_bench(url, tmp_path / "c", "--engine-info", str(tmp_path / "i.json"), engine="c")
    ok = crosscheck([str(tmp_path / "a.json"), str(tmp_path / "b.json")])
    assert ok["comparable"] and ok["unknown"] == 0 and ok["engines"] == ["a", "b"]
    assert ok["checks"]["prompt_tokens"]["compared"] == 8
    bad = crosscheck([str(tmp_path / "a.json"), str(tmp_path / "c.json")])
    assert not bad["comparable"] and bad["checks"]["prompt_tokens"]["differing"] == 8
    with serving(fake_vllm([])) as url:
        run_bench(url, tmp_path / "d", "--seed", "1", engine="d")
    diff = crosscheck([str(tmp_path / "a.json"), str(tmp_path / "d.json")])
    assert diff["checks"]["request"]["seed"]["status"] == "mismatch"
    assert diff["checks"]["hardware_precision"]["gpu_name"]["status"] == "unknown"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cc_main([str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 0
        assert cc_main([str(tmp_path / "a.json"), str(tmp_path / "c.json")]) == 1
    assert "NOT comparable" in buf.getvalue()


# ------------------------------------------------------------------------------------------------ ExpertFlow server
def test_expertflow_server_accepts_ignore_eos(tmp_path):
    from expertflow.server.protocol import generation_config, parse_chat, parse_completion  # noqa: PLC0415
    req = parse_completion({"model": "m", "prompt": "x", "max_tokens": 4, "ignore_eos": True})
    assert generation_config(req, 16, 4096).ignore_eos is True
    req = parse_chat({"model": "m", "messages": [{"role": "user", "content": "x"}]})
    assert generation_config(req, 16, 4096).ignore_eos is False
    from expertflow.server.errors import APIError  # noqa: PLC0415
    with pytest.raises(APIError):
        parse_completion({"model": "m", "prompt": "x", "ignore_eos": "yes please"})

    from test_server import live  # noqa: PLC0415

    from expertflow.api_types import EngineConfig  # noqa: PLC0415
    from expertflow.server import ServerSettings, create_app  # noqa: PLC0415
    from expertflow.server.fake_engine import FAKE_MODEL, FakeEngine  # noqa: PLC0415
    eng = FakeEngine(EngineConfig(model=FAKE_MODEL, device="cpu"), token_delay_s=0.001)
    with live(create_app(eng, ServerSettings(max_concurrency=4, max_queue=16))) as (url, _):
        argv = ["http", "--url", url, "--model", FAKE_MODEL, "--endpoint", "chat", "--num-requests", "6",
                "--concurrency", "3", "--output-len", "5", "--warmup", "1", "--ignore-eos", "--engine-label",
                "expertflow", "--out", str(tmp_path / "ef")]
        assert main(argv) == 0
    d = json.loads((tmp_path / "ef.json").read_text())
    assert d["manifest"]["engine"] == "expertflow"
    assert all(r["usage"] and r["done"] and r["n_out"] == 5 for r in d["runs"][0]["records"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rescore_main([str(tmp_path / "ef.json"), "--target", "250,25", "--target", "500,50", "--target", "1000,100"])
    assert len(list(csv.DictReader(io.StringIO(buf.getvalue())))) == 3


def test_server_port_zero_writes_port_file(tmp_path):
    import threading  # noqa: PLC0415
    import time  # noqa: PLC0415

    import httpx  # noqa: PLC0415

    from expertflow.server.serve import main as serve_main  # noqa: PLC0415
    pf = tmp_path / "port"
    t = threading.Thread(target=serve_main, args=(["--fake", "--port", "0", "--port-file", str(pf),
                                                   "--log-level", "warning"],), daemon=True)
    t.start()
    for _ in range(200):
        if pf.exists() and pf.read_text().strip():
            break
        time.sleep(0.05)
    port = int(pf.read_text())
    assert port > 0
    for _ in range(200):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/ready", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    assert httpx.get(f"http://127.0.0.1:{port}/ready", timeout=2).status_code == 200


# ------------------------------------------------------------------------------------------------ workloads
def _poisson_original(items, rate, seed):
    rng = random.Random(f"arrivals|{seed}")
    t = 0.0
    out = []
    for k, _ in enumerate(items):
        if k > 0:
            t += rng.expovariate(rate)
        out.append(t)
    return out


def test_poisson_unchanged_gamma_and_shift():
    a = W.poisson_arrivals(W.fixed(300, 8), 3.0, 5)
    assert [it.arrival_s for it in a] == _poisson_original(a, 3.0, 5)
    g1 = W.poisson_arrivals(W.fixed(2000, 8), 3.0, 5, burstiness=0.25)
    g2 = W.poisson_arrivals(W.fixed(2000, 8), 3.0, 5, burstiness=0.25)
    assert W.workload_hash(g1) == W.workload_hash(g2) != W.workload_hash(a)
    gaps = [y.arrival_s - x.arrival_s for x, y in zip(g1, g1[1:])]
    mean = sum(gaps) / len(gaps)
    cv = (sum((x - mean) ** 2 for x in gaps) / len(gaps)) ** 0.5 / mean
    assert 0.8 / 3.0 < mean < 1.25 / 3.0 and 1.6 < cv < 2.4        # shape 0.25: CV = 2
    with pytest.raises(ValueError):
        W.poisson_arrivals(W.fixed(3, 8), 1.0, 0, burstiness=0)
    s = W.build("shift", 9, 0, 7, 0.0, 1, shift_lens=[2, 50, 10])
    assert [len(it.prompt.split()) for it in s] == [2, 2, 2, 50, 50, 50, 10, 10, 10]
    assert all(it.max_tokens == 7 for it in s)
    assert W.workload_hash(s) == W.workload_hash(W.build("shift", 9, 0, 7, 0.0, 1, shift_lens=[2, 50, 10]))
    with pytest.raises(ValueError):
        W.build("shift", 3, 0, 7, 0.0, 1)


def test_cli_shift_and_bursty_offline(tmp_path):
    out = tmp_path / "s"
    assert main(["offline", "--fake", "--workload", "shift", "--shift-lens", "4,40", "--num-requests", "6",
                 "--rate", "200", "--burstiness", "0.5", "--concurrency", "2", "--output-len", "3", "--warmup", "0",
                 "--out", str(out)]) == 0
    wl = json.loads(out.with_suffix(".json").read_text())["manifest"]["workload"]
    assert wl["arrival"] == "gamma" and wl["burstiness"] == 0.5 and wl["shift_lens"] == [4, 40]
    with pytest.raises(SystemExit):
        main(["offline", "--fake", "--burstiness", "0.5", "--num-requests", "2"])
    with pytest.raises(SystemExit):
        main(["offline", "--fake", "--workload", "shift", "--num-requests", "2"])


# ------------------------------------------------------------------------------------------------ HF reference
def test_hf_reference_engine_matches_stock_greedy(tmp_path):
    pytest.importorskip("transformers")
    import sdk_helpers as H  # noqa: PLC0415

    from expertflow.api_types import GenerationConfig  # noqa: PLC0415
    from expertflow.bench.hf_reference import HFReferenceEngine  # noqa: PLC0415
    H.use_cache(tmp_path / "cache")
    path = H.demo_path()
    eng = HFReferenceEngine(str(path), dtype="float32", device="cpu")
    for p in H.PROMPTS[:3]:
        ids = eng._encode(p)
        want = H.hf_reference(path, ids, 8)
        got = [ev.token_id for ev in eng.stream(p, GenerationConfig(max_new_tokens=8)) if ev.token_id >= 0]
        assert got == want
        evs = list(eng.stream(p, GenerationConfig(max_new_tokens=12, ignore_eos=True)))
        assert len([e for e in evs if e.token_id >= 0]) == 12 and evs[-1].finished and evs[-1].finish_reason == "length"
    r = eng.generate(H.PROMPTS[1], GenerationConfig(max_new_tokens=5, ignore_eos=True))
    assert r.usage.completion_tokens == 5 and r.finish_reason == "length"
    assert eng.stats().requests_completed >= 7

    from test_server import live  # noqa: PLC0415

    from expertflow.server import ServerSettings, create_app  # noqa: PLC0415
    with live(create_app(eng, ServerSettings(max_concurrency=1, max_queue=16, model_name="tiny"))) as (url, _):
        assert main(["http", "--url", url, "--model", "tiny", "--endpoint", "chat", "--num-requests", "4",
                     "--concurrency", "2", "--output-len", "6", "--warmup", "1", "--ignore-eos", "--engine-label",
                     "hf-reference", "--out", str(tmp_path / "hf")]) == 0
    d = json.loads((tmp_path / "hf.json").read_text())
    assert all(r["usage"] and r["n_out"] == 6 and r["error"] is None for r in d["runs"][0]["records"])


# ------------------------------------------------------------------------------------------------ walltime guard
def test_walltime_estimates(tmp_path):
    from expertflow.bench import walltime as WT  # noqa: PLC0415
    assert WT.estimate(WT.measured(str(tmp_path)), 200, 128, 8) is None
    with serving(fake_vllm([])) as url:
        run_bench(url, tmp_path / "c2", n=4)                 # closed loop, concurrency 2
    rows = WT.measured(str(tmp_path))
    assert len(rows) == 1 and rows[0]["closed"] and rows[0]["concurrency"] == 2
    t = rows[0]["output_tok_s"]
    closed = WT.estimate(rows, 100, 6, 8)
    assert closed == pytest.approx(100 * 6 / t * 1.2 + 30)
    slow_rate = WT.estimate(rows, 100, 6, 256, rate=0.5)
    assert slow_rate >= 100 / 0.5 * 1.2 + 30                 # arrival-bound: at least N / rate
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        WT.main(["--dir", str(tmp_path), "--n", "10", "--out-len", "6", "--concurrency", "1"])
    assert int(buf.getvalue()) >= 30


# ------------------------------------------------------------------------------------------------ campaign collect
def test_collect_campaign(tmp_path):
    from expertflow.bench.collect import collect  # noqa: PLC0415
    from expertflow.bench.collect import main as collect_main  # noqa: PLC0415
    info = tmp_path / "i.json"
    info.write_text(json.dumps({"gpu_name": "G", "gpu_count": 1, "version": "v", "dtype": "bfloat16",
                                "model_revision": "r", "tokenizer_sha256": "t"}))
    for eng in ("vllm", "expertflow"):
        (tmp_path / "out" / eng).mkdir(parents=True)
        (tmp_path / "out" / eng / "engine.json").write_text(info.read_text())
        with serving(fake_vllm([])) as url:
            run_bench(url, tmp_path / "out" / eng / "closed-c2", "--engine-info", str(info), engine=eng)
    (tmp_path / "out" / "env-1").mkdir()
    (tmp_path / "out" / "env-1" / "versions.json").write_text("{}")
    rep = crosscheck([str(tmp_path / "out" / e / "closed-c2.json") for e in ("vllm", "expertflow")])
    (tmp_path / "out" / "crosscheck-closed-c2.json").write_text(json.dumps(rep))
    rows = collect(str(tmp_path / "out"))
    assert sorted(r["engine"] for r in rows) == ["expertflow", "vllm"]
    assert all(r["crosscheck"] == "comparable" and r["setting"] == "closed-c2" and r["completed"] == 8 for r in rows)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        collect_main([str(tmp_path / "out")])
    assert len(list(csv.DictReader(io.StringIO(buf.getvalue())))) == 2
