"""Collect a baseline campaign directory into one CSV (one row per engine and setting).

    python -m expertflow.bench.collect OUT > baselines.csv

OUT is the directory written by slurm/v3/baseline-serving.sbatch: ``OUT/<engine>/<setting>.json`` exports and
``OUT/crosscheck-<setting>.json`` reports. Each row carries the crosscheck verdict for its setting, so rows of a
setting whose inputs did not match (or were not checked) are visibly marked. Values are copied from the exports;
nothing is recomputed except what ``expertflow.bench.stats.summarize`` already defines. Descriptive only: a single
run per setting has no confidence interval.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

FIELDS = ["engine", "setting", "gpu_name", "gpu_count", "engine_version", "workload_hash", "requests", "completed",
          "failed", "elapsed_s", "output_tok_s", "output_tok_s_per_gpu", "req_s", "ttft_ms.p50", "ttft_ms.p99",
          "tpot_ms.p50", "tpot_end_ms.p50", "tpot_end_ms.p99", "itl_ms.p50", "itl_ms.p99", "e2e_ms.p50", "e2e_ms.p99",
          "chunks_per_token", "budget_mismatch", "gpu_peak_mem_gib", "gpu_util_mean_pct", "crosscheck"]


def _get(d: dict, dotted: str):
    for k in dotted.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def collect(out: str) -> list[dict]:
    root = Path(out)
    verdict = {}
    for p in root.glob("crosscheck-*.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
            verdict[p.stem[len("crosscheck-"):]] = "comparable" if r.get("comparable") else "NOT comparable"
        except (OSError, ValueError):
            verdict[p.stem[len("crosscheck-"):]] = "unreadable"
    rows = []
    for p in sorted(root.glob("*/*.json")):
        if p.name in ("engine.json", "probe.json") or ".failed-" in p.name or p.name.startswith(("engine-", "models-")):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            m = d["manifest"]
            if m.get("tool") != "expertflow.bench":
                continue
        except (OSError, ValueError, KeyError):
            continue
        info = m.get("engine_info") or {}
        for run in d["runs"]:
            s = run["summary"]
            row = dict(engine=m.get("engine"), setting=p.stem, gpu_name=info.get("gpu_name"),
                       gpu_count=info.get("gpu_count"), engine_version=info.get("version"),
                       workload_hash=m["workload"].get("hash"), crosscheck=verdict.get(p.stem, "not checked"))
            for k in FIELDS:
                if k not in row:
                    row[k] = _get(s, k)
            mem = _get(run, "gpu.memory.peak_used_bytes")
            row["gpu_peak_mem_gib"] = round(max(mem) / 2**30, 2) if mem else None
            util = _get(run, "gpu.utilization.mean_pct")
            row["gpu_util_mean_pct"] = round(sum(util) / len(util), 1) if util else None
            rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m expertflow.bench.collect", description=__doc__.split("\n")[0])
    ap.add_argument("out")
    a = ap.parse_args(argv)
    rows = collect(a.out)
    w = csv.DictWriter(sys.stdout, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r[k]) for k in FIELDS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
