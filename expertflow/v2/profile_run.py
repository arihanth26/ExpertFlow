"""V2 runner blocks: real-model profiling, kernel/sync counting, correctness and timed comparisons.

The V1 ``Runner`` (expertflow/runner.py) executes these through block types prefixed ``v2_``; every
block writes one resumable result file like any other block. Profiling blocks and timed blocks are
separate: timed comparisons (``v2_set``) never run with profiling on.

Blocks
  v2_equivalence  teacher-forced logits of every arm vs the V1 EP primary path on development prompts
                  (plus the batch-1 noise floor), and greedy generation agreement.
  v2_profile      per-phase CUDA-event and host breakdown per layer call (detail timers), grouped by
                  rank-token bucket, for every arm; fits the V2 cost model (cost_v2.json) from the arms
                  named in ``fit_from``.
  v2_kernels      kernel launches and host syncs per phase from a short torch.profiler pass and
                  torch.cuda sync debug mode.
  v2_set          timed matched comparison on a V2 development workload (same requests for every arm,
                  randomized arm order, warm-up), with per-block batch size, prompt and output lengths.

Standalone use (one block through the runner):
  srun ... python -m expertflow.v2.profile_run --run-dir R --model-path M --data-dir D --deadline EPOCH
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .. import quality as Q
from ..engine import Request
from . import workloads_v2 as W2
from .core import CostParams

BUCKETS = ((0, 0, "idle"), (1, 16, "t1-16"), (17, 256, "t17-256"), (257, 2048, "t257-2k"), (2049, 1 << 40, "t2k+"))


def _bucket(t):
    for lo, hi, name in BUCKETS:
        if lo <= t <= hi:
            return name
    return "other"


# ------------------------------------------------------------------------------------------------
# arm resolution (called from Runner.apply_arm for arms carrying a "v2" field)
# ------------------------------------------------------------------------------------------------

def resolve_v2(runner, v2):
    """Return a plain dict config. cost='calib' loads <run_dir>/calib/cost_v2.json when present
    (else the documented priors, recorded as such)."""
    v2 = dict(v2 or {})
    if v2.get("cost") == "calib":
        p = Path(runner.calib_dir) / "cost_v2.json"
        v2["cost"] = json.loads(p.read_text()) if p.exists() else CostParams().to_dict()
    return v2


def _state_summary(runner):
    st = runner.ctx.v2state
    if st is None or not any(m.v2 is not None for m in runner.moe.values()):
        return None
    return st.summary()


# ------------------------------------------------------------------------------------------------
# requests
# ------------------------------------------------------------------------------------------------

def build_reqs(runner, b):
    rate = b.get("rate")
    if isinstance(rate, str):
        cap = json.loads((runner.calib_dir / "capacity.json").read_text())["req_s"]
        rate = cap * float(rate.replace("cap", "")) / 100
    split = b.get("split", "development")
    data_dir, fresh = runner.data_dir, False
    if split in W2.FRESH_SPLITS:
        data_dir, fresh = verify_freeze(runner, b), True
    reqs = W2.build(b["scenario"], split, b["seed"], b["n"], runner.world, runner.tok, data_dir, rate_per_s=rate,
                    out_len=tuple(b.get("out_len", (64, 192))), dwell=b.get("dwell", 32),
                    max_prompt_tokens=b.get("max_prompt_tokens", 512), min_prompt_tokens=b.get("min_prompt_tokens", 0),
                    fresh_ok=fresh)
    return reqs, rate


def verify_freeze(runner, b):
    """Held-out blocks may read the pool only when the run's frozen file exists, its sha256 equals the
    block's ``frozen_sha256``, and the pool's manifest matches the sha256 recorded at freeze time. The frozen
    file is frozen_v2.json (V2-C) or, for V3-C blocks that name it, frozen_v3.json.
    Returns the held-out data directory (sibling 'v2c' of the prepared data directory)."""
    import hashlib
    name = b.get("frozen_file", "frozen_v2.json")
    if name not in ("frozen_v2.json", "frozen_v3.json"):
        raise RuntimeError(f"unknown frozen file {name!r}")
    f = Path(runner.run_dir) / name
    if not f.exists():
        raise RuntimeError(f"held-out block without {name} in the run directory")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    if sha != b.get("frozen_sha256"):
        raise RuntimeError(f"{name} does not match the block's frozen_sha256")
    fz = json.loads(f.read_text())
    d = Path(runner.data_dir).parent / "v2c"  # no resolve(): prepared may be a symlink into V1 data
    man = d / "manifest.json"
    if not man.exists() or hashlib.sha256(man.read_bytes()).hexdigest() != fz.get("fresh_manifest_sha256"):
        raise RuntimeError("held-out pool manifest missing or different from the one recorded at freeze")
    return d


class _Batch:
    """Temporarily override the engine's max batch."""

    def __init__(self, runner, mb):
        self.r, self.mb = runner, mb

    def __enter__(self):
        self.old = self.r.engine.max_batch
        if self.mb:
            self.r.engine.max_batch = int(self.mb)

    def __exit__(self, *a):
        self.r.engine.max_batch = self.old


# ------------------------------------------------------------------------------------------------
# v2_calib: routing counts (for prefix-fit placements) and capacity (for open-loop rates)
# ------------------------------------------------------------------------------------------------

def block_v2_calib(runner, b):
    """Calibration split only. Writes <run>/calib/counts.npy and capacity.json (V1 file formats), so
    'prefix' placements and 'capN' rates work in V2 plans. Does not touch V1 run directories."""
    from ..runner import atomic_write
    reqs, _ = build_reqs(runner, dict(b, scenario=b.get("scenario", "natural"), split=b.get("split", "calibration"),
                                      seed=b.get("seed", 1), n=b.get("n", 128), out_len=b.get("out_len", (64, 192))))
    runner.apply_arm(dict(placement="uniform", extra=b.get("extra", runner.extra), policy="primary"))
    for m in runner.moe.values():
        m.count_acc = torch.zeros(runner.E, dtype=torch.long, device=runner.device)
    allr = runner.serve(reqs)
    c = torch.stack([runner.moe[l].count_acc for l in runner.layers]).double()
    dist.all_reduce(c)
    for m in runner.moe.values():
        m.count_acc = None
    s = runner.summarize(allr)
    cap = dict(req_s=s["req_s"], out_tok_s=s["out_tok_s"], elapsed_s=s["elapsed_s"], source="v2_calib fixed-arrival primary run")
    if runner.rank == 0:
        runner.calib_dir.mkdir(parents=True, exist_ok=True)
        np.save(runner.calib_dir / "counts.npy", c.cpu().numpy())
        atomic_write(runner.calib_dir / "capacity.json", json.dumps(cap))
    dist.barrier()
    cn = c.cpu().numpy()
    share = cn.max(1) / np.maximum(cn.sum(1), 1)
    return dict(capacity=cap, counts_total=float(cn.sum()), hottest_expert_share=dict(mean=float(share.mean()), max=float(share.max())))


# ------------------------------------------------------------------------------------------------
# v2_equivalence
# ------------------------------------------------------------------------------------------------

def block_v2_equivalence(runner, b):
    n, L = b.get("n_seqs", 8), b.get("seq_len", 256)
    reqs, _ = build_reqs(runner, dict(b, scenario="natural", split=b.get("split", "development"), seed=b.get("seed", 17), n=n,
                                      out_len=(8, 8), max_prompt_tokens=L))
    seqs = [r.prompt_ids[:L] for r in reqs]
    ids, mask = Q._pad(seqs)
    base = None
    res = {}
    arms = [dict(name="v1-primary", placement="keep", policy="primary"),
            dict(name="v1-primary-batch1", placement="keep", policy="primary")] + list(b["arms"])
    for arm in arms:
        runner.apply_arm(dict(arm, placement="keep"))  # same placement for every arm and the baseline
        batches = [(ids, mask)] if arm["name"] != "v1-primary-batch1" else [(ids[i:i + 1], mask[i:i + 1]) for i in range(n)]
        if runner.rank != 0:
            batches = []
        got = []
        for _ in range(b.get("repeats", 2)):  # second pass: tables and EMA state warmed by the first
            got = []
            for (_, bm), lg in Q.lockstep_forward(runner.engine, batches):
                got.append(lg[bm.bool().to(runner.device)].to("cpu", torch.bfloat16))
        if runner.rank == 0:
            cand = torch.cat(got)
            if base is None:
                base = cand
            else:
                res[arm["name"]] = Q.logits_agreement(base, cand)
                res[arm["name"]]["v2_state"] = _state_summary(runner)
        dist.barrier()
    # greedy generation agreement on development prompts
    greqs = [Request(r.rid, r.cls, 0.0, r.prompt_ids, b.get("gen_len", 48), r.rank) for r in reqs]
    gens = {}
    for arm in [dict(name="v1-primary", placement="keep", policy="primary")] + list(b["arms"]):
        runner.apply_arm(dict(arm, placement="keep"))
        allr = runner.serve(greqs, warm=False)
        gens[arm["name"]] = {q["rid"]: q["tokens"] for rr in allr for q in rr["requests"]}
    g0 = gens["v1-primary"]
    gen = {k: dict(exact_sequences=sum(v[r] == g0[r] for r in g0), n=len(g0),
                   token_agreement=float(np.mean([np.mean(np.array(v[r]) == np.array(g0[r])) for r in g0])))
           for k, v in gens.items() if k != "v1-primary"}
    return dict(n_seqs=n, seq_len=L, agreement=res, generation=gen,
                note="v1-primary-batch1 is the batch-composition noise floor of the unchanged V1 path")


# ------------------------------------------------------------------------------------------------
# v2_profile
# ------------------------------------------------------------------------------------------------

def _aggregate(sink):
    """Compact per-bucket phase table from detailed per-call records of one rank."""
    out = {}
    for rec in sink:
        d = rec.get("ms_detail")
        if not d:
            continue
        bk = _bucket(rec["tokens"])
        g = out.setdefault(bk, dict(n=0, gpu={}, host={}, seq=d["seq"], tokens=[], recv=[], active=[], remote=[], modes={}))
        g["n"] += 1
        for k, v in d["gpu"].items():
            g["gpu"].setdefault(k, []).append(v)
        for k, v in d["host"].items():
            g["host"].setdefault(k, []).append(v)
        g["tokens"].append(rec["tokens"])
        g["recv"].append(rec["recv"])
        g["active"].append(rec.get("active_slots", sum(1 for c in rec["slot_counts"] if c)))
        g["remote"].append(max(rec["sent_remote"], rec["recv_remote"]))
        m = rec.get("v2_mode", "v1")
        g["modes"][m] = g["modes"].get(m, 0) + 1
    res = {}
    for bk, g in out.items():
        stat = lambda xs: dict(mean=float(np.mean(xs)), p50=float(np.median(xs)), p90=float(np.percentile(xs, 90)))
        res[bk] = dict(n=g["n"], seq=g["seq"], modes=g["modes"],
                       gpu={k: stat(v) for k, v in g["gpu"].items()}, host={k: stat(v) for k, v in g["host"].items()},
                       tokens=float(np.mean(g["tokens"])), recv=float(np.mean(g["recv"])), active=float(np.mean(g["active"])),
                       remote=float(np.mean(g["remote"])),
                       total_gpu_ms=float(np.mean([sum(x) for x in zip(*g["gpu"].values())])) if g["gpu"] else None)
    return res


def _fit_rows(sink):
    """(active_slots, recv, remote, compute_ms, a2a_ms, gather_ms, decide_ms) per busy call."""
    rows = []
    for rec in sink:
        d = rec.get("ms_detail")
        if not d or rec["recv"] == 0:
            continue
        g = d["gpu"]
        rows.append((rec.get("active_slots", sum(1 for c in rec["slot_counts"] if c)), rec["recv"],
                     max(rec["sent_remote"], rec["recv_remote"]), g.get("compute", np.nan),
                     g.get("a2a_dispatch", 0.0) + g.get("a2a_combine", 0.0), g.get("gather", np.nan),
                     g.get("plan", 0.0) + g.get("assign", 0.0) + g.get("decide", 0.0)))
    return rows


def fit_cost(rows_by_arm, gather_arm=None, decide_arm=None):
    """Least squares on all busy calls: compute_ms ~ a*active + b*recv ; a2a_ms ~ c0 + c*remote.
    gather/decide from the arms that perform them. Returns CostParams dict (microseconds)."""
    allr = np.array([r for rows in rows_by_arm.values() for r in rows], float)
    cp = CostParams(measured=True, source="v2_profile fit")
    if len(allr) >= 8:
        X = np.c_[allr[:, 0], allr[:, 1]]
        ok = np.isfinite(allr[:, 3])
        coef, *_ = np.linalg.lstsq(X[ok], allr[ok, 3], rcond=None)
        cp.a_slot_us, cp.b_tok_us = float(max(coef[0], 0) * 1e3), float(max(coef[1], 0) * 1e3)
        X2 = np.c_[np.ones(len(allr)), allr[:, 2]]
        coef2, *_ = np.linalg.lstsq(X2, allr[:, 4], rcond=None)
        cp.c_remote_us = float(max(coef2[1], 0) * 1e3 / 2)  # dispatch + combine: per direction
    if gather_arm and gather_arm in rows_by_arm and rows_by_arm[gather_arm]:
        g = np.array(rows_by_arm[gather_arm], float)[:, 5]
        g = g[np.isfinite(g)]
        if len(g):
            cp.gather_us = float(np.median(g) * 1e3)
    if decide_arm and decide_arm in rows_by_arm and rows_by_arm[decide_arm]:
        dd = np.array(rows_by_arm[decide_arm], float)[:, 6]
        cp.decide_us = float(np.median(dd) * 1e3)
    return cp.to_dict()


def block_v2_profile(runner, b):
    """Profiled runs (not timed comparisons). Every arm serves the same short development workload."""
    reqs, rate = build_reqs(runner, b)
    ctx = runner.ctx
    out = dict(rate_req_s=rate, n=len(reqs), arms={})
    fit_rows = {}
    with _Batch(runner, b.get("max_batch")):
        for arm in b["arms"]:
            if runner.agree_stop(60):
                out["incomplete"] = True
                break
            runner.apply_arm(arm)
            ctx.profile_detail, ctx.phase_sink, ctx.sync_count = True, [], 0
            try:
                allr = runner.serve(reqs, profile=True)
            finally:
                sink, syncs = ctx.phase_sink, ctx.sync_count
                ctx.profile_detail, ctx.phase_sink = False, None
            agg = _aggregate(sink)
            rows = _fit_rows(sink)
            per_rank = runner.gather_obj(dict(agg=agg, syncs=syncs, calls=len(sink), rows=rows[:4000]))
            s = runner.summarize(allr)
            rec = dict(arm=arm, elapsed_s=s["elapsed_s"], out_tok_s=s["out_tok_s"], profiled=True,
                       per_rank=[dict(agg=p["agg"], explicit_syncs_per_call=p["syncs"] / max(p["calls"], 1)) for p in per_rank],
                       v2_state=_state_summary(runner))
            fit_rows[arm["name"]] = [r for p in per_rank for r in p["rows"]]
            out["arms"][arm["name"]] = rec
            runner.log(b["id"], arm["name"], "profiled", f"elapsed={s['elapsed_s']:.2f}s")
    if b.get("fit_from"):
        sel = {k: v for k, v in fit_rows.items() if k in b["fit_from"]}
        cost = fit_cost(sel | {k: fit_rows[k] for k in (b.get("gather_arm"), b.get("decide_arm")) if k in fit_rows},
                        b.get("gather_arm"), b.get("decide_arm"))
        out["cost_fit"] = cost
        if runner.rank == 0:
            runner.calib_dir.mkdir(parents=True, exist_ok=True)
            from ..runner import atomic_write
            atomic_write(runner.calib_dir / "cost_v2.json", json.dumps(cost))
        dist.barrier()
    return out


# ------------------------------------------------------------------------------------------------
# v2_kernels
# ------------------------------------------------------------------------------------------------

def _kernel_counts(prof, seqs):
    """Attribute CUDA launches and syncs to phases via the 'ef:after:<phase>' record_function ranges."""
    evs = [e for e in prof.events()]
    rngs = [e for e in evs if e.name.startswith("ef:after:")]
    rt = [e for e in evs if ("LaunchKernel" in e.name or "Synchronize" in e.name or e.name in ("cudaMemcpyAsync", "cudaMemcpy"))]
    rt.sort(key=lambda e: e.time_range.start)
    starts = np.array([e.time_range.start for e in rt], float)
    nxt = {}
    for seq in seqs:
        full = ["start"] + list(seq)
        for a, b_ in zip(full, full[1:]):
            nxt.setdefault(a, b_)
    out = {}
    for r in rngs:
        a = r.name[len("ef:after:"):]
        ph = nxt.get(a, f"after:{a}")
        lo, hi = np.searchsorted(starts, r.time_range.start), np.searchsorted(starts, r.time_range.end, side="right")
        d = out.setdefault(ph, dict(ranges=0, launches=0, syncs=0, memcpy=0))
        d["ranges"] += 1
        for e in rt[lo:hi]:
            if e.thread != r.thread:
                continue
            if "LaunchKernel" in e.name:
                d["launches"] += 1
            elif "Synchronize" in e.name:
                d["syncs"] += 1
            else:
                d["memcpy"] += 1
    for d in out.values():
        n = max(d["ranges"], 1)
        d.update(launches_per_call=d["launches"] / n, syncs_per_call=d["syncs"] / n, memcpy_per_call=d["memcpy"] / n)
    return out


def block_v2_kernels(runner, b):
    """Short pass per arm under torch.profiler (runtime launch and sync calls per phase) and a
    second short pass under CUDA sync debug mode. Results are counts, not timings."""
    from torch.profiler import ProfilerActivity, profile
    ctx = runner.ctx
    reqs, _ = build_reqs(runner, dict(b, n=b.get("n", 2 * runner.world)))
    out = {}
    for arm in b["arms"]:
        runner.apply_arm(arm)
        runner.serve(reqs, warm=False)  # warm tables / EMA
        ctx.profile_detail, ctx.profile_kernels, ctx.phase_sink = True, True, []
        try:
            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if ctx.is_cuda() else [])
            with profile(activities=acts) as prof:
                runner.serve(reqs, warm=False, profile=True)
        finally:
            ctx.profile_kernels = False
            sink = ctx.phase_sink
            ctx.profile_detail, ctx.phase_sink = False, None
        seqs = {tuple(r["ms_detail"]["seq"]) for r in sink if r.get("ms_detail")}
        counts = _kernel_counts(prof, seqs)
        del prof
        sync_warn = None
        if ctx.is_cuda():
            torch.cuda.set_sync_debug_mode("warn")
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    allr = runner.serve(reqs, warm=False)
                calls = sum(len(rr["layers"]) for rr in allr[:1])
                sync_warn = dict(total=sum(1 for x in w if "synchroniz" in str(x.message).lower()), layer_calls_rank0=calls)
            finally:
                torch.cuda.set_sync_debug_mode(0)
        per_rank = runner.gather_obj(dict(counts=counts, sync_warn=sync_warn))
        out[arm["name"]] = dict(arm=arm, rank0=per_rank[0], ranks_launches_total=[sum(v["launches"] for v in p["counts"].values()) for p in per_rank])
        runner.log(b["id"], arm["name"], "kernel counts done")
    return out


# ------------------------------------------------------------------------------------------------
# v2_set (timed)
# ------------------------------------------------------------------------------------------------

def block_v2_set(runner, b):
    """Matched timed comparison; same structure as Runner.block_set, V2 workloads, no profiling."""
    from ..runner import sha_json
    reqs, rate = build_reqs(runner, b)
    from ..workloads import workload_hash
    wh = workload_hash(reqs)
    arms = b["arms"]
    rng = np.random.default_rng(int(sha_json([b["id"]])[:8], 16))
    order = list(rng.permutation(len(arms)))
    out = dict(workload_hash=wh, rate_req_s=rate, workload=W2.describe(b["scenario"]), order=[arms[i]["name"] for i in order], arms={})
    with _Batch(runner, b.get("max_batch")):
        for i in order:
            arm = arms[i]
            if runner.agree_stop(60):
                out["incomplete"] = True
                break
            info = runner.apply_arm(arm)
            t0 = time.time()
            allr = runner.serve(reqs, profile=False)
            s = runner.summarize(allr)
            s["arm"], s["setup"] = arm, info
            s["wall_s"] = time.time() - t0
            s["v2_state"] = _state_summary(runner)
            if b.get("keep_raw", True):
                s["raw"] = runner.raw_samples(allr)
            out["arms"][arm["name"]] = s
            runner.log(b["id"], arm["name"], f"elapsed={s['elapsed_s']:.2f}s", f"out_tok_s={s['out_tok_s']:.0f}",
                       f"imb_mean={s.get('moe', {}).get('imbalance', {}).get('mean')}")
    return out


# ------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Run one v2_profile block through the V1 runner")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--scenario", default="natural")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    from ..runner import Runner
    from .plans_v2 import PROFILE_ARMS
    plan = dict(world=int(os.environ.get("WORLD_SIZE", "1")), extra=16, max_batch=16, margin_s=300, est_factor=1.2,
                blocks=[dict(id=f"v2-profile-{a.scenario}", type="v2_profile", scenario=a.scenario, split="development", seed=101,
                             n=a.n, out_len=[32, 64], arms=PROFILE_ARMS, est_s=900)])
    r = Runner(plan, a.run_dir, a.model_path, a.data_dir, a.deadline)
    try:
        r.run()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
