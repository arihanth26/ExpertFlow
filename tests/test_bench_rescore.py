"""CPU regression tests for streaming integrity and latency target sweeps."""
import argparse
import asyncio
import contextlib
import csv
import io
import tempfile
import time
import unittest
from pathlib import Path

from expertflow.bench.http_load import _one
from expertflow.bench.report import export, manifest
from expertflow.bench.rescore import main, rescore, target
from expertflow.bench.stats import summarize


def record(**kwargs):
    return {**dict(idx=0, scheduled_s=0, sent_s=0, token_times_s=[0.1, 0.2], n_out=2,
                   n_prompt=5, end_s=0.21, error=None), **kwargs}


def fixture(records, mode="offline"):
    m = manifest(mode, {}, dict(n=len(records), hash="test-only"), "fake", {})
    return dict(manifest=m, runs=[dict(label="test", dispatch="primary", repeat=0,
                                      records=records, summary=summarize(records, 2), gpu={}, cost={})])


class Stream:
    status_code = 200

    def __init__(self, tail):
        self.tail = tail

    @contextlib.asynccontextmanager
    async def stream(self, *args, **kwargs):
        yield self

    async def aiter_lines(self):
        yield 'data: {"choices":[{"text":"a"}]}'
        if self.tail:
            yield self.tail


def receive(tail):
    return asyncio.run(_one(Stream(tail), "/", {"_idx": 0}, {}, time.perf_counter(), 0, False))


class TestRescore(unittest.TestCase):
    def test_stream_truncation(self):
        r = receive("")
        self.assertIn("incomplete", r["error"])
        self.assertEqual(summarize([r], 1)["output_tokens"], 0)

    def test_terminal_signals(self):
        self.assertTrue(receive("data: [DONE]")["done"])
        self.assertIsNone(receive('data: {"choices":[{"finish_reason":"stop"}]}')["error"])

    def test_missing_timing(self):
        for r in (record(n_out=10, token_times_s=[0.1]), record(token_times_s=[], ttft_engine_s=0.1),
                  record(n_out=0), record(usage=False)):
            s = summarize([r], 1, dict(ttft_ms=200, tpot_ms=200))["slo"]
            self.assertEqual((s["met"], s["unmeasured"]), (0, 1))

    def test_one_token_and_failure(self):
        rows = rescore(fixture([record(n_out=1, token_times_s=[0.1]), record(idx=1, error="timeout")]),
                       [(200, 1)])
        self.assertEqual(rows[0]["attainment"], 0.5)
        self.assertEqual(rows[0]["failed"], 1)

    def test_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = export(fixture([record()]), str(Path(tmp) / "run"))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main([str(path), "--target", "200,50", "--target", "200,150"])
            rows = list(csv.DictReader(io.StringIO(output.getvalue())))
            self.assertEqual([r["goodput_req_s"] for r in rows], ["0.0", "0.5"])
            self.assertEqual(rows[0]["e2e_ms.p99"], "")

    def test_http_evidence(self):
        for kwargs in ({"usage": False, "done": True}, {"usage": True}):
            with self.assertRaises(ValueError):
                rescore(fixture([record(**kwargs)], "http"), [(100, 50)])
        self.assertEqual(rescore(fixture([record(usage=True, finish="stop")], "http"),
                                 [(200, 150)])[0]["met"], 1)

    def test_tail_threshold(self):
        row = rescore(fixture([record(idx=i) for i in range(100)]), [(200, 150)])[0]
        for p in (50, 90, 95, 99):
            self.assertEqual(row[f"ttft_ms.p{p}"], 100)

    def test_invalid_targets(self):
        for spec in ("-1,1", "nan,1", "1,inf", "1", "0,0"):
            with self.assertRaises(argparse.ArgumentTypeError):
                target(spec)

    def test_missing_or_duplicate_records(self):
        data = fixture([record(), record()])
        with self.assertRaises(ValueError):
            rescore(data, [(100, 50)])
        del data["runs"][0]["records"]
        with self.assertRaises(ValueError):
            rescore(data, [(100, 50)])
