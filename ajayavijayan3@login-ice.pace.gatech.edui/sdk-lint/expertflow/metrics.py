"""Metric definitions (milliseconds unless stated). See docs/METHODOLOGY.md.

TTFT: first token time minus *scheduled* arrival. ITL: gaps between consecutive emitted tokens of a
request. TPOT: (last - first) / (n_out - 1) for n_out >= 2. E2E: last token minus scheduled arrival.
Queue wait: admission minus scheduled arrival. Per-request and per-token samples stay separate.
Percentiles need ``min_n`` samples; p99 below 100 samples is reported as None (insufficient).
"""
from __future__ import annotations

import numpy as np

PCTS = (50, 90, 95, 99)


def describe(x, min_n_p99=100):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    out = dict(count=int(len(x)))
    if len(x) == 0:
        return dict(out, mean=None, p50=None, p90=None, p95=None, p99=None)
    out["mean"] = float(x.mean())
    for p in PCTS:
        need = {50: 1, 90: 10, 95: 20, 99: min_n_p99}[p]
        out[f"p{p}"] = float(np.percentile(x, p)) if len(x) >= need else None
    return out


def request_samples(requests):
    ttft, e2e, tpot, itl, queue, nout, nprompt = [], [], [], [], [], [], []
    for r in requests:
        tt = np.asarray(r["token_times"], float) * 1e3
        arr = r["arrival"] * 1e3
        if len(tt) == 0:
            continue
        ttft.append(tt[0] - arr)
        e2e.append(tt[-1] - arr)
        queue.append(r["admitted"] * 1e3 - arr)
        if len(tt) >= 2:
            tpot.append((tt[-1] - tt[0]) / (len(tt) - 1))
            itl.extend(np.diff(tt).tolist())
        nout.append(len(tt))
        nprompt.append(r["n_prompt"])
    return dict(ttft=ttft, e2e=e2e, tpot=tpot, itl=itl, queue=queue, nout=nout, nprompt=nprompt)


def layer_table(rank_results):
    """Stack per-rank layer rows into arrays indexed [step, layer, rank]."""
    from .engine import LAYER_COLS
    R = len(rank_results)
    rows = [np.asarray(rr["layers"], float) if len(rr["layers"]) else np.zeros((0, len(LAYER_COLS))) for rr in rank_results]
    keys = sorted({(int(a), int(b)) for rw in rows for a, b in rw[:, :2]})
    idx = {k: i for i, k in enumerate(keys)}
    out = np.full((len(keys), R, len(LAYER_COLS)), np.nan)
    for r, rw in enumerate(rows):
        for row in rw:
            out[idx[(int(row[0]), int(row[1]))], r] = row
    return keys, out


def summarize_run(rank_results, slo=None, hidden=None, bytes_per_elem=2, gpus=None):
    """Aggregate one run (list of per-rank result dicts)."""
    from .engine import LAYER_COLS
    reqs = [q for rr in rank_results for q in rr["requests"]]
    s = request_samples(reqs)
    elapsed = max(rr["elapsed_s"] for rr in rank_results)
    n_out = int(sum(s["nout"]))
    n_prompt = int(sum(s["nprompt"]))
    complete = [q for q in reqs if len(q["tokens"]) > 0]
    G = gpus or len(rank_results)
    out = dict(elapsed_s=elapsed, requests=len(reqs), completed=len(complete), output_tokens=n_out, prompt_tokens=n_prompt,
               out_tok_s=n_out / elapsed, total_tok_s=(n_out + n_prompt) / elapsed, out_tok_s_per_gpu=n_out / elapsed / G,
               req_s=len(complete) / elapsed, truncated=any(rr.get("truncated") for rr in rank_results),
               peak_mem_bytes=max(rr["peak_mem_bytes"] for rr in rank_results))
    for k in ("ttft", "e2e", "tpot", "itl", "queue"):
        out[k] = describe(s[k])
    if slo:
        ok = 0
        for q in reqs:
            tt = np.asarray(q["token_times"]) * 1e3
            if len(tt) == 0:
                continue
            ttft = tt[0] - q["arrival"] * 1e3
            tpot = (tt[-1] - tt[0]) / (len(tt) - 1) if len(tt) > 1 else 0.0
            if ttft <= slo["ttft_ms"] and tpot <= slo["tpot_ms"]:
                ok += 1
        out["goodput_req_s"] = ok / elapsed
        out["slo_attainment"] = ok / max(len(reqs), 1)
    # phase step times (rank-max per step)
    steps = {}
    for rr in rank_results:
        for (st, t, ms, ph, nt) in rr["steps"]:
            a = steps.setdefault(st, [0.0, ph, 0])
            a[0] = max(a[0], ms)
            if ph != "idle":
                a[1] = ph
            a[2] += nt
    for ph in ("prefill", "decode"):
        ms = [v[0] for v in steps.values() if v[1] == ph]
        nt = sum(v[2] for v in steps.values() if v[1] == ph)
        out[f"{ph}_steps"] = len(ms)
        out[f"{ph}_tok_s"] = nt / (sum(ms) / 1e3) if ms and sum(ms) > 0 else None
    keys, T = layer_table(rank_results)
    if len(keys):
        c = {n: i for i, n in enumerate(LAYER_COLS)}
        recv = T[:, :, c["recv"]]
        tot = recv.sum(1)
        busy = tot > 0
        mx = np.nanmax(recv, 1)
        mean = np.nanmean(recv, 1)
        imb = mx[busy] / mean[busy]
        cv = np.nanstd(recv, 1)[busy] / mean[busy]
        remote = np.nansum(T[:, :, c["sent_remote"]])
        out["moe"] = dict(layer_steps=int(busy.sum()), imbalance=describe(imb), cv=describe(cv),
                          assignments=float(np.nansum(recv)), remote_assignments=float(remote),
                          remote_fraction=float(remote / max(np.nansum(recv), 1)))
        if hidden:
            out["moe"]["dispatch_bytes"] = float(remote * hidden * bytes_per_elem)
            out["moe"]["combine_bytes"] = float(remote * hidden * bytes_per_elem)
        phases = [n for n in LAYER_COLS if n.startswith("ms_")]
        if np.isfinite(T[:, :, c["ms_compute"]]).any():
            rankmax = {p: np.nanmax(T[:, :, c[p]], 1)[busy] for p in phases}
            out["moe"]["phase_ms"] = {p[3:]: describe(v) for p, v in rankmax.items()}
            layer_ms = np.nanmax(np.nansum(T[:, :, [c[p] for p in phases]], 2), 1)[busy]
            out["moe"]["layer_ms"] = describe(layer_ms)
    return out


def calibration_rows(rank_results):
    """(maxload, maxremote, compute_ms, comm_ms, total_ms) per layer-step, rank-max, from profiled runs."""
    from .engine import LAYER_COLS
    keys, T = layer_table(rank_results)
    c = {n: i for i, n in enumerate(LAYER_COLS)}
    recv = T[:, :, c["recv"]]
    remote = np.maximum(T[:, :, c["sent_remote"]], T[:, :, c["recv_remote"]])
    comp = T[:, :, c["ms_compute"]]
    comm = T[:, :, c["ms_a2a_dispatch"]] + T[:, :, c["ms_a2a_combine"]]
    phases = [c[n] for n in LAYER_COLS if n.startswith("ms_")]
    total = np.nansum(T[:, :, phases], 2)
    busy = np.nansum(recv, 1) > 0
    return np.c_[np.nanmax(recv, 1), np.nanmax(remote, 1), np.nanmax(comp, 1), np.nanmax(comm, 1), np.nanmax(total, 1)][busy]
