"""Walltime estimates for one benchmark setting from runs of the same engine that already finished.

Used by slurm/v3/baseline-serving.sbatch to decide whether a setting can finish before the job's time limit (a
setting that cannot is deferred to the next job instead of being killed half way, which would waste its GPU time).

    python -m expertflow.bench.walltime --dir RESULTS/ENGINE --n 200 --out-len 128 --concurrency 8
    python -m expertflow.bench.walltime --dir RESULTS/ENGINE --n 200 --out-len 128 --rate 2 --concurrency 256

Prints the estimate in whole seconds, or ``unknown`` when no finished run of this engine exists. The model is
deliberately simple and conservative:

* closed loop at concurrency c: N x out_len / T(c'), with T the measured output tokens/s and c' the largest measured
  concurrency not above c (throughput is assumed not to fall as concurrency rises);
* open loop at rate r: max(N / r, N x out_len / T_max) plus one mean single-request latency, with T_max the highest
  measured throughput at or below the setting's concurrency cap;
* then x 1.2 and + 30 s.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional


def measured(directory: str) -> list[dict]:
    """(concurrency, closed, output_tok_s, e2e_mean_s) of every finished HTTP export in ``directory``."""
    out = []
    for p in sorted(Path(directory).glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            m = d["manifest"]
            if m.get("tool") != "expertflow.bench" or m.get("mode") != "http":
                continue
            for run in d["runs"]:
                s = run["summary"]
                if not s.get("completed") or not s.get("output_tok_s"):
                    continue
                out.append(dict(concurrency=int(m["workload"]["concurrency"]),
                                closed=m["workload"].get("arrival") == "closed_loop",
                                output_tok_s=float(s["output_tok_s"]),
                                e2e_mean_s=(s["e2e_ms"].get("mean") or 0.0) / 1e3,
                                out_per_req=s["output_tokens"] / s["completed"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def estimate(rows: list[dict], n: int, out_len: int, concurrency: int, rate: Optional[float] = None) -> Optional[float]:
    if not rows:
        return None
    closed = [r for r in rows if r["closed"]]
    usable = [r for r in closed if r["concurrency"] <= concurrency] or [min(closed or rows,
                                                                            key=lambda r: r["concurrency"])]
    tokens = n * out_len
    # single-request latency scaled to this output length
    lat = min((r["e2e_mean_s"] * out_len / max(r["out_per_req"], 1.0) for r in rows if r["e2e_mean_s"] > 0),
              default=0.0)
    if rate is None:
        best = max(usable, key=lambda r: r["concurrency"])
        t = tokens / best["output_tok_s"]
    else:
        cap = [r["output_tok_s"] for r in rows if r["concurrency"] <= concurrency] or [r["output_tok_s"] for r in rows]
        t = max(n / rate if math.isfinite(rate) else 0.0, tokens / max(cap)) + lat
    return t * 1.2 + 30.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m expertflow.bench.walltime", description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out-len", type=int, required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--rate", type=float, default=None)
    a = ap.parse_args(argv)
    est = estimate(measured(a.dir), a.n, a.out_len, a.concurrency, a.rate)
    print("unknown" if est is None else int(math.ceil(est)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
