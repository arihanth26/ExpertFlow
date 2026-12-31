"""Benchmark examples using the Python entry point of ``python -m expertflow.bench``.

1. Serving-stack smoke test with the deterministic FakeEngine (CPU, seconds, no model). The numbers describe the
   server and harness only, never model performance:

       python examples/benchmark.py fake

2. Dispatch-policy comparison on a real model (GPU; identical seeded workload for every policy, ABBA order):

       python examples/benchmark.py offline --model Qwen/Qwen3-30B-A3B-Instruct-2507

3. Load test of a running server (start it with `python -m expertflow.server ...` first):

       python examples/benchmark.py http --model expertflow/fake-echo

Results go to results/bench/<name>.json and .csv; see docs/benchmarking.md for definitions.
"""
from __future__ import annotations

import sys

from expertflow.bench import main as bench


def fake() -> int:
    return bench(["offline", "--fake", "--fake-token-delay", "0.002", "--dispatch", "primary,round_robin",
                  "--workload", "synthetic", "--input-len", "64", "--output-len", "32", "--len-jitter", "0.5",
                  "--num-requests", "120", "--rate", "200", "--concurrency", "1", "--repeats", "2",
                  "--out", "results/bench/example-fake"])


def offline(model: str) -> int:
    return bench(["offline", "--model", model, "--dispatch", "primary,waterfill", "--workload", "synthetic",
                  "--input-len", "512", "--output-len", "128", "--len-jitter", "0.25", "--num-requests", "200",
                  "--exec-mode", "batch", "--repeats", "2", "--slo-ttft-ms", "2000", "--slo-tpot-ms", "100",
                  "--out", "results/bench/example-offline"])


def http(model: str, url: str = "http://127.0.0.1:8000") -> int:
    return bench(["http", "--url", url, "--model", model, "--endpoint", "chat", "--workload", "fixed",
                  "--num-requests", "100", "--rate", "4", "--concurrency", "16", "--output-len", "64",
                  "--out", "results/bench/example-http"])


if __name__ == "__main__":
    args = sys.argv[1:] or ["fake"]
    if args[0] == "fake":
        sys.exit(fake())
    model = args[args.index("--model") + 1] if "--model" in args else "expertflow/fake-echo"
    if args[0] == "offline":
        sys.exit(offline(model))
    if args[0] == "http":
        sys.exit(http(model))
    sys.exit(f"unknown example {args[0]!r}: use fake, offline or http")
