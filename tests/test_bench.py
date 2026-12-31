"""Benchmark tool tests: statistics on known inputs, export formats, FakeEngine end to end (offline and HTTP)."""
from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest

from expertflow.api_types import EngineConfig
from expertflow.bench import main
from expertflow.bench import offline as OFF
from expertflow.bench import workload as W
from expertflow.bench.hardware import GpuSampler
from expertflow.bench.report import clean, export
from expertflow.bench.stats import cost_estimate, describe_ms, request_metrics, summarize
from expertflow.server.fake_engine import FAKE_MODEL, FakeEngine


def rec(idx, sched, times, n_out=None, n_prompt=5, error=None, end=None, sent=None):
    return dict(idx=idx, scheduled_s=sched, sent_s=sched if sent is None else sent, token_times_s=list(times),
                n_out=len(times) if n_out is None else n_out, n_prompt=n_prompt, error=error,
                end_s=(times[-1] if times else sched) if end is None else end)


# ------------------------------------------------------------------------------------------------ statistics
def test_request_metrics_known_values():
    m = request_metrics(rec(0, 1.0, [1.1, 1.2, 1.4], sent=1.05))
    assert m["ttft_ms"] == pytest.approx(100.0)
    assert m["itl_ms"] == pytest.approx([100.0, 200.0])
    assert m["tpot_ms"] == pytest.approx(150.0)
    assert m["e2e_ms"] == pytest.approx(400.0)
    assert m["queue_ms"] == pytest.approx(50.0)
    one = request_metrics(rec(1, 0.0, [0.5]))
    assert one["tpot_ms"] is None and one["itl_ms"] == [] and one["ttft_ms"] == pytest.approx(500.0)
    bad = request_metrics(rec(2, 0.0, [0.5], error="HTTP 429"))
    assert bad["ttft_ms"] is None and bad["e2e_ms"] is None


def test_summarize_throughput_goodput_and_errors():
    recs = [rec(0, 0.0, [0.1, 0.2, 0.3]),            # ttft 100, tpot 100
            rec(1, 0.0, [0.5, 0.7, 0.9]),            # ttft 500, tpot 200
            rec(2, 1.0, [1.05, 1.06, 1.07, 1.08]),   # ttft 50, tpot 10
            rec(3, 1.0, [], error="HTTP 429 queue_full: busy")]
    s = summarize(recs, elapsed_s=2.0, slo={"ttft_ms": 200, "tpot_ms": 150}, n_gpus=2)
    assert s["requests"] == 4 and s["completed"] == 3 and s["failed"] == 1
    assert s["errors"] == {"HTTP 429 queue_full": 1}
    assert s["output_tokens"] == 10 and s["prompt_tokens"] == 15
    assert s["output_tok_s"] == pytest.approx(5.0) and s["output_tok_s_per_gpu"] == pytest.approx(2.5)
    assert s["total_tok_s"] == pytest.approx(12.5) and s["req_s"] == pytest.approx(1.5)
    assert s["ttft_ms"]["mean"] == pytest.approx((100 + 500 + 50) / 3)
    assert s["ttft_ms"]["p50"] == pytest.approx(100.0)
    assert s["tpot_ms"]["p50"] == pytest.approx(100.0)
    assert s["itl_ms"]["count"] == 7
    assert s["slo"]["met"] == 2 and s["slo"]["attainment"] == pytest.approx(0.5)
    assert s["slo"]["goodput_req_s"] == pytest.approx(1.0)
    # small samples: p90/p95/p99 are null with reasons
    assert s["ttft_ms"]["p99"] is None and "100" in s["ttft_ms"]["reasons"]["p99"]
    assert s["ttft_ms"]["p90"] is None and s["ttft_ms"]["reasons"]["p90"].startswith("requires >= 10")
    s2 = summarize(recs, 2.0)
    assert s2["output_tok_s_per_gpu"] is None and "GPU count" in s2["output_tok_s_per_gpu_reason"]
    assert "slo" not in s2


def test_percentiles_match_numpy_with_enough_samples():
    rng = np.random.default_rng(0)
    ttft = rng.gamma(2.0, 50.0, size=150)
    recs = [rec(i, 0.0, [t / 1e3, t / 1e3 + 0.01]) for i, t in enumerate(ttft)]
    s = summarize(recs, 10.0)
    for p in (50, 90, 95, 99):
        assert s["ttft_ms"][f"p{p}"] == pytest.approx(float(np.percentile(ttft, p)))
    assert "reasons" not in s["ttft_ms"]
    d = describe_ms([])
    assert d["count"] == 0 and d["mean"] is None and "mean" in d["reasons"]


def test_cost_estimate_and_states():
    c = cost_estimate(2.0, 4, 1800.0, 1_000_000)
    assert c["state"] == "estimate" and c["usd"] == pytest.approx(4.0)
    assert c["usd_per_million_output_tokens"] == pytest.approx(4.0)
    assert cost_estimate(None, 4, 10, 10)["state"] == "unavailable"
    assert cost_estimate(2.0, None, 10, 10)["state"] == "unavailable"


def test_gpu_sampler_never_invents_values():
    g = GpuSampler(nvml_indices=None).start()
    out = g.stop()
    if not g.ok:      # CPU node: everything unavailable, with a reason
        for k in ("utilization", "memory", "energy"):
            assert out[k]["state"] == "unavailable" and out[k]["reason"]
    else:
        for k in ("utilization", "memory", "energy"):
            assert out[k]["state"] in ("measured", "unavailable")


# ------------------------------------------------------------------------------------------------ workloads
def test_workloads_deterministic(tmp_path):
    a = W.poisson_arrivals(W.synthetic(50, 64, 32, 0.5, seed=3), rate=4.0, seed=3)
    b = W.poisson_arrivals(W.synthetic(50, 64, 32, 0.5, seed=3), rate=4.0, seed=3)
    assert W.workload_hash(a) == W.workload_hash(b)
    assert a[0].arrival_s == 0.0 and all(x.arrival_s <= y.arrival_s for x, y in zip(a, a[1:]))
    gaps = np.diff([it.arrival_s for it in a])
    assert 0.1 < gaps.mean() < 0.5
    assert all(16 <= it.max_tokens <= 48 for it in a)
    c = W.poisson_arrivals(W.synthetic(50, 64, 32, 0.5, seed=4), rate=4.0, seed=4)
    assert W.workload_hash(a) != W.workload_hash(c)
    inf = W.poisson_arrivals(W.fixed(5, 8), float("inf"), 0)
    assert all(it.arrival_s == 0.0 for it in inf)
    p = tmp_path / "w.jsonl"
    p.write_text('{"prompt": "a b c", "max_tokens": 3}\n\n{"messages": [{"role": "user", "content": "x"}]}\n')
    items = W.from_jsonl(str(p), 5, 7)
    assert [it.max_tokens for it in items] == [3, 7, 3, 7, 3] and items[1].messages
    p.write_text('{"text": "a"}\n')
    with pytest.raises(ValueError):
        W.from_jsonl(str(p), None, 4)


# ------------------------------------------------------------------------------------------------ offline driver
def test_offline_closed_and_open_loop():
    eng = FakeEngine(EngineConfig(model=FAKE_MODEL, device="cpu"), token_delay_s=0.001)
    items = W.fixed(12, 5)
    recs, el = OFF.run(eng, items, "stream", concurrency=3)
    assert len(recs) == 12 and all(r["n_out"] == 5 and r["error"] is None for r in recs)
    assert all(len(r["token_times_s"]) == 5 for r in recs) and el > 0
    s = summarize(recs, el)
    assert s["output_tokens"] == 60 and s["completed"] == 12
    items = W.poisson_arrivals(W.fixed(10, 3), rate=200.0, seed=1)
    recs, el = OFF.run(eng, items, "stream", concurrency=2)
    assert [r["scheduled_s"] for r in recs] == [it.arrival_s for it in items]
    assert all(r["sent_s"] >= r["scheduled_s"] - 1e-6 for r in recs)
    recs, el = OFF.run(eng, W.fixed(5, 4), "batch")
    assert all(r["n_out"] == 4 and r["ttft_engine_s"] is not None for r in recs)


def test_offline_refuses_unsafe_concurrency():
    class NotThreadSafe(FakeEngine):
        thread_safe = False

    with pytest.raises(ValueError, match="thread-safe"):
        OFF.run(NotThreadSafe(), W.fixed(4, 2), "stream", concurrency=2)


def test_cli_offline_fake_end_to_end(tmp_path, capsys):
    out = tmp_path / "res" / "run1"
    rc = main(["offline", "--fake", "--dispatch", "primary,round_robin", "--num-requests", "8", "--concurrency", "2",
               "--output-len", "4", "--repeats", "2", "--warmup", "1", "--gpu-hour-usd", "1.5", "--num-gpus", "1",
               "--out", str(out)])
    assert rc == 0
    j = json.loads((tmp_path / "res" / "run1.json").read_text())
    assert j["manifest"]["engine"] == "fake" and j["manifest"]["notes"]
    assert j["manifest"]["workload"]["hash"] and j["manifest"]["software"]["python"]
    assert [(r["dispatch"], r["repeat"]) for r in j["runs"]] == [("primary", 0), ("round_robin", 0),
                                                                ("round_robin", 1), ("primary", 1)]
    for r in j["runs"]:
        s = r["summary"]
        assert s["completed"] == 8 and s["output_tokens"] == 32 and len(r["records"]) == 8
        assert r["engine_stats"]["dispatch"] == r["dispatch"]
        assert r["engine_stats"]["moe_imbalance_mean"] is None
        assert r["gpu"]["energy"]["state"] == "unavailable"
        assert r["cost"]["state"] == "estimate"
    assert set(j["comparison"]["policies"]) == {"primary", "round_robin"}
    rows = list(csv.DictReader(open(tmp_path / "res" / "run1.csv")))
    assert len(rows) == 4 and rows[0]["dispatch"] == "primary" and float(rows[0]["output_tok_s"]) > 0
    assert rows[0]["ttft_ms.p99"] == ""         # < 100 samples
    assert "TTFT p50" in capsys.readouterr().out


def test_cli_validation():
    with pytest.raises(SystemExit):
        main(["offline", "--fake", "--dispatch", "primary,bogus"])
    with pytest.raises(SystemExit):
        main(["offline", "--num-requests", "2"])


def test_export_strict_json(tmp_path):
    res = {"manifest": {}, "runs": [{"label": "x", "dispatch": "p", "repeat": 0,
                                     "summary": {"a": float("nan"), "b": {"c": 1.0}, "l": [1, 2]}}]}
    jp, cp = export(res, str(tmp_path / "o.json"))
    assert jp.name == "o.json" and cp.name == "o.csv"
    assert json.loads(jp.read_text())["runs"][0]["summary"]["a"] is None
    assert clean({"x": [math.inf]}) == {"x": [None]}
    row = next(csv.DictReader(open(cp)))
    assert row["b.c"] == "1.0" and row["l"] == "[1, 2]"


# ------------------------------------------------------------------------------------------------ http mode
def test_cli_http_against_live_server(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from test_server import live  # noqa: PLC0415

    from expertflow.server import ServerSettings, create_app  # noqa: PLC0415
    eng = FakeEngine(EngineConfig(model=FAKE_MODEL, device="cpu"), token_delay_s=0.002)
    app = create_app(eng, ServerSettings(api_key="bench-key", max_concurrency=2, max_queue=16))
    monkeypatch.setenv("BENCH_KEY", "bench-key")
    with live(app) as (url, _):
        for endpoint in ("completions", "chat"):
            out = tmp_path / endpoint
            rc = main(["http", "--url", url, "--model", FAKE_MODEL, "--endpoint", endpoint, "--num-requests", "6",
                       "--concurrency", "2", "--output-len", "3", "--api-key-env", "BENCH_KEY", "--warmup", "1",
                       "--out", str(out)])
            assert rc == 0
            j = json.loads(out.with_suffix(".json").read_text())
            s = j["runs"][0]["summary"]
            assert s["completed"] == 6 and s["output_tokens"] == 18 and s["tokens_from_chunks"] is False
            assert s["ttft_ms"]["count"] == 6 and s["itl_ms"]["count"] == 12
            assert "bench-key" not in out.with_suffix(".json").read_text()
        # open loop with rate and a wrong key: every request fails with 401, recorded not retried
        monkeypatch.setenv("BENCH_KEY", "wrong")
        rc = main(["http", "--url", url, "--model", FAKE_MODEL, "--num-requests", "4", "--rate", "50",
                   "--output-len", "2", "--api-key-env", "BENCH_KEY", "--warmup", "0", "--out", str(tmp_path / "f")])
        s = json.loads((tmp_path / "f.json").read_text())["runs"][0]["summary"]
        assert s["failed"] == 4 and list(s["errors"]) == ["HTTP 401 invalid_api_key"]
