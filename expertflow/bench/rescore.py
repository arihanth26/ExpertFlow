"""Rescore schema-1 benchmark JSON across fixed latency targets without running inference."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from .stats import request_metrics, score_targets, summarize


def target(spec: str) -> tuple[float, float]:
    try:
        first, token = map(float, spec.split(","))
        if all(math.isfinite(x) and x > 0 for x in (first, token)):
            return first, token
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected positive TTFT,TPOT in milliseconds")


def rescore(data: dict, targets: list[tuple[float, float]]) -> list[dict]:
    m = data["manifest"]
    if m["tool"] != "expertflow.bench" or m["schema"] != 1 or m["mode"] not in ("offline", "http"):
        raise ValueError("expected expertflow.bench schema 1")
    workload = m["workload"]
    if not data["runs"] or not workload["hash"] or workload["n"] < 1:
        raise ValueError("empty benchmark or missing workload hash")
    rows = []
    for run in data["runs"]:
        records = run.get("records")
        if not records or len(records) != workload["n"] or len({r["idx"] for r in records}) != len(records):
            raise ValueError("need complete, unique request records (omit --no-records)")
        elapsed = run["summary"]["elapsed_s"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid elapsed time")
        for r in records:
            if m["mode"] == "http" and r.get("error") is None:
                if not r.get("usage"):
                    raise ValueError("missing server token counts, cannot compare chunk counts as tokens")
                if not (r.get("done") or r.get("finish")):
                    raise ValueError("cannot verify stream termination in this export")
        s = summarize(records, elapsed)
        per = [request_metrics(r) for r in records]
        for first, token in targets:
            slo = score_targets(records, per, elapsed, dict(ttft_ms=first, tpot_ms=token))
            row = dict(engine=m["engine"], mode=m["mode"], workload_hash=workload["hash"],
                       label=run["label"], dispatch=run["dispatch"], repeat=run["repeat"],
                       target_ttft_ms=first, target_tpot_ms=token)
            for key in ("requests", "completed", "failed", "output_tokens", "output_tok_s", "req_s"):
                row[key] = s[key]
            for key in ("met", "unmeasured", "attainment", "goodput_req_s"):
                row[key] = slo[key]
            for metric in ("ttft_ms", "tpot_ms", "tpot_end_ms", "e2e_ms"):
                for p in ("count", "p50", "p90", "p95", "p99"):
                    row[f"{metric}.{p}"] = s[metric][p]
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--target", action="append", required=True, type=target, metavar="TTFT_MS,TPOT_MS")
    args = parser.parse_args(argv)
    try:
        rows = rescore(json.loads(args.input.read_text(encoding="utf-8")), args.target)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(f"cannot rescore benchmark: {exc}")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
