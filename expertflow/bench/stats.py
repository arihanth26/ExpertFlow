"""Benchmark statistics (milliseconds unless stated), consistent with expertflow/metrics.py.

Per-request record fields (seconds, relative to the run start t0):
    scheduled_s     scheduled arrival (open loop) or issue time (closed loop)
    sent_s          time the request was handed to the engine or sent over HTTP
    token_times_s   arrival time of each emitted token (offline) or each non-empty content chunk (HTTP)
    end_s           completion time (also set on failure)
    n_out           completion tokens (engine count or server usage; chunk count only when usage is missing)
    n_prompt        prompt tokens, or None when unknown
    error           None on success, else a short message

Definitions: TTFT = first token - scheduled arrival (includes client-side queueing, so open-loop overload is not
hidden). ITL = gaps between consecutive token (or chunk) times. TPOT = (last - first) / (n_out - 1) for n_out >= 2.
TPOT_end = (end - first) / (n_out - 1): the same quantity timed to the end of the stream, which stays correct when the
last tokens decode to no text (for example special tokens generated with ignore_eos) and so produce no chunk.
E2E = end - scheduled arrival. Percentiles need enough samples: p90 >= 10, p95 >= 20, p99 >= 100; otherwise the value is
null and ``reasons`` says why.
"""
from __future__ import annotations

from typing import Optional, Sequence

from ..metrics import describe

MIN_N = {"p50": 1, "p90": 10, "p95": 20, "p99": 100}


def describe_ms(values: Sequence[float]) -> dict:
    d = describe(values, min_n_p99=MIN_N["p99"])
    reasons = {k: f"requires >= {n} samples (have {d['count']})" for k, n in MIN_N.items() if d.get(k) is None
               and d["count"] < n}
    if d["count"] == 0:
        reasons["mean"] = "no samples"
    if reasons:
        d["reasons"] = reasons
    return d


def request_metrics(r: dict) -> dict:
    tt = r.get("token_times_s") or []
    sched = r["scheduled_s"]
    out = dict(ttft_ms=None, tpot_ms=None, tpot_end_ms=None, e2e_ms=None, queue_ms=None, itl_ms=[])
    if r.get("sent_s") is not None:
        out["queue_ms"] = (r["sent_s"] - sched) * 1e3
    if r.get("error") is not None:
        return out
    if tt:
        out["ttft_ms"] = (tt[0] - sched) * 1e3
        out["itl_ms"] = [(b - a) * 1e3 for a, b in zip(tt, tt[1:])]
        n = int(r.get("n_out") or 0)
        if n >= 2 and len(tt) >= 2:
            out["tpot_ms"] = (tt[-1] - tt[0]) * 1e3 / (n - 1)
        if n >= 2 and r.get("end_s") is not None:
            # to the end of the stream: robust when trailing tokens decode to no text (no chunk to time)
            out["tpot_end_ms"] = (r["end_s"] - tt[0]) * 1e3 / (n - 1)
    elif r.get("ttft_engine_s") is not None:      # batch mode: engine-reported TTFT after submission
        out["ttft_ms"] = ((r["sent_s"] - sched) + r["ttft_engine_s"]) * 1e3
    if r.get("end_s") is not None:
        out["e2e_ms"] = (r["end_s"] - sched) * 1e3
    return out


def summarize(records: Sequence[dict], elapsed_s: float, slo: Optional[dict] = None,
              n_gpus: Optional[int] = None) -> dict:
    """Aggregate one run. ``slo`` = {"ttft_ms": float, "tpot_ms": float}; ``n_gpus`` for per-GPU throughput."""
    per = [request_metrics(r) for r in records]
    ok = [r for r in records if r.get("error") is None]
    errors: dict = {}
    for r in records:
        if r.get("error") is not None:
            k = str(r["error"]).split(":")[0][:60]
            errors[k] = errors.get(k, 0) + 1
    n_out = sum(int(r.get("n_out") or 0) for r in ok)
    prompts = [r.get("n_prompt") for r in ok]
    n_prompt = sum(prompts) if prompts and all(p is not None for p in prompts) else None
    el = float(elapsed_s)
    s = dict(requests=len(records), completed=len(ok), failed=len(records) - len(ok), errors=errors,
             elapsed_s=el, output_tokens=n_out, prompt_tokens=n_prompt,
             output_tok_s=n_out / el if el > 0 else None,
             total_tok_s=(n_out + n_prompt) / el if el > 0 and n_prompt is not None else None,
             req_s=len(ok) / el if el > 0 else None,
             output_tok_s_per_gpu=None)
    if n_gpus and s["output_tok_s"] is not None:
        s["output_tok_s_per_gpu"] = s["output_tok_s"] / n_gpus
    else:
        s["output_tok_s_per_gpu_reason"] = "GPU count unknown (pass --num-gpus)" if not n_gpus else "no throughput"
    s["ttft_ms"] = describe_ms([p["ttft_ms"] for p in per if p["ttft_ms"] is not None])
    s["tpot_ms"] = describe_ms([p["tpot_ms"] for p in per if p["tpot_ms"] is not None])
    s["tpot_end_ms"] = describe_ms([p["tpot_end_ms"] for p in per if p["tpot_end_ms"] is not None])
    s["itl_ms"] = describe_ms([x for p in per for x in p["itl_ms"]])
    s["e2e_ms"] = describe_ms([p["e2e_ms"] for p in per if p["e2e_ms"] is not None])
    s["queue_ms"] = describe_ms([p["queue_ms"] for p in per if p["queue_ms"] is not None])
    if slo:
        s["slo"] = score_targets(records, per, el, slo)
    return s


def score_targets(records, per, el, slo):
    """Count only demonstrated SLO hits. Keep failures and missing timings in the denominator."""
    good = unmeasured = 0
    for r, p in zip(records, per):
        if r.get("error") is not None:
            continue
        n = int(r.get("n_out") or 0)
        if r.get("usage") is False or n < 1 or p["ttft_ms"] is None or (n > 1 and p["tpot_ms"] is None):
            unmeasured += 1
            continue
        tpot_ok = n == 1 or p["tpot_ms"] <= slo["tpot_ms"]
        if p["ttft_ms"] <= slo["ttft_ms"] and tpot_ok:
            good += 1
    return dict(slo, met=good, unmeasured=unmeasured, attainment=good / len(records) if records else None,
            goodput_req_s=good / el if el > 0 else None)


def cost_estimate(gpu_hour_usd: Optional[float], n_gpus: Optional[int], elapsed_s: float,
                  output_tokens: int) -> dict:
    """Cost from a user-supplied price only. Always labelled as an estimate."""
    if gpu_hour_usd is None:
        return {"state": "unavailable", "reason": "no --gpu-hour-usd given"}
    if not n_gpus:
        return {"state": "unavailable", "reason": "GPU count unknown"}
    usd = gpu_hour_usd * n_gpus * elapsed_s / 3600.0
    return {"state": "estimate", "basis": "user-supplied USD per GPU-hour x GPUs x wall time; excludes idle, "
                                          "storage, network and host costs",
            "gpu_hour_usd": gpu_hour_usd, "gpus": n_gpus, "usd": usd,
            "usd_per_million_output_tokens": usd / output_tokens * 1e6 if output_tokens else None}
