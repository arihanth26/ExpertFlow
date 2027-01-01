"""GPU smoke checks for the fixed-capacity execution path. One process per GPU (or MIG slice), NCCL.

    srun ... python -m expertflow.v3.fc_gpu --out OUT.json [--quick]

Sections (rank 0 writes one JSON file):
  equivalence  small random MoE: fixedcap (every count-free policy, dense and grouped compute) against
               the existing EP path in float32 and bfloat16, with the bf16 batch-composition noise floor
               of the existing path (same inputs split into two batches) for scale.
  graph        CUDA graph capture of decode MoE layers (fixed rows, stats off, device step counter):
               replay output against eager output, for several inputs.
  bench        one decode MoE layer with Qwen3-30B-A3B-shaped random weights (hidden 2048, 128 experts,
               top-8, moe intermediate 768, 16 replica slots): existing path vs fixedcap primary / lookup /
               whole_uniform (eager, dense and grouped) and fixedcap primary replayed from a CUDA graph.
               Per layer: GPU time from CUDA events around a chain of `depth` layer calls (divided by
               depth), host wall time including the final synchronize, and a phase breakdown from the
               EF_PROFILE detail timers with explicit host syncs per call.
Random weights, random router: the routing distribution is not the real model's. The real-model check and
the end-to-end comparison are runner plans (expertflow/v3/plans_fc.py).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist

from .. import placement as pl
from ..ep import EPContext, EPMoE, read_stats
from ..fixedcap import COUNT_FREE


def _layer(ctx, p, W13, W2, Wg, k, policy, exec_, dtype, **fc):
    s = p.slots[ctx.rank]
    dev = ctx.device
    w13 = torch.stack([W13[e] if e >= 0 else torch.zeros_like(W13[0]) for e in s]).to(dev, dtype)
    w2 = torch.stack([W2[e] if e >= 0 else torch.zeros_like(W2[0]) for e in s]).to(dev, dtype)
    kw = {}
    if policy == "v2":
        kw["v2"] = dict(mode="primary", compute="auto")
    return EPMoE(0, ctx, Wg.to(dev, dtype), p, w13, w2, k, True, policy=policy, exec=exec_, fixedcap=fc or None, **kw)


def _weights(E, H, I, seed=0, scale=None):
    g = torch.Generator().manual_seed(seed)
    s13 = scale or 1 / np.sqrt(H)
    s2 = scale or 1 / np.sqrt(I)
    return (torch.randn(E, 2 * I, H, generator=g) * s13, torch.randn(E, H, I, generator=g) * s2,
            torch.randn(E, H, generator=g) / np.sqrt(H))


def _sync(dev, free=False):
    if dev.type == "cuda":
        torch.cuda.synchronize()
        if free:
            torch.cuda.empty_cache()


class _Ev:
    """CUDA event, or a host clock when running the CPU dry run."""

    def __init__(self, dev):
        self.e = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
        self.t = None

    def record(self):
        if self.e is not None:
            self.e.record()
        else:
            self.t = time.perf_counter()

    def elapsed_time(self, other):
        return self.e.elapsed_time(other.e) if self.e is not None else (other.t - self.t) * 1e3


def _maxdiff(a, b):
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


def _gmax(v, dev):
    t = torch.tensor([v], device=dev, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


# ------------------------------------------------------------------------------------------------

def equivalence(ctx):
    dev, R, rank = ctx.device, ctx.world, ctx.rank
    E, H, I, k = 16, 64, 32, 4
    W13, W2, Wg = _weights(E, H, I, seed=1)
    p = pl.greedy_replicate(np.random.default_rng(0).gamma(0.5, size=E) + 0.01, R, R)
    out = {}
    for T in (0, 1, 5, 16):
        Tl = [T, max(T - 1, 0), 0, T][rank % 4] if T else 0
        torch.manual_seed(1000 + rank + T)
        x = torch.randn(Tl, H, device=dev)
        row = {}
        for dt_name, dt in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
            xx = x.to(dt)
            ep = _layer(ctx, p, W13, W2, Wg, k, "primary", "ep", dt)
            base = ep(xx)
            h = Tl // 2
            split = torch.cat([ep(xx[:h]), ep(xx[h:])])  # noise floor: same tokens, other batch composition
            row[f"{dt_name}_noise_floor"] = _gmax(_maxdiff(base, split), dev)
            for pol in COUNT_FREE:
                for comp in ("dense", "fold", "grouped"):
                    if comp == "grouped" and dt != torch.bfloat16:
                        continue
                    m = _layer(ctx, p, W13, W2, Wg, k, pol, "fixedcap", dt, compute=comp)
                    got = m(xx)
                    st = read_stats([m])
                    row[f"{dt_name}_{pol}_{comp}"] = _gmax(_maxdiff(got, base), dev)
                    if pol == "lookup":  # model-dtype partial sums on the return path
                        mb = _layer(ctx, p, W13, W2, Wg, k, pol, "fixedcap", dt, compute=comp, combine_dtype="model")
                        row[f"{dt_name}_{pol}_{comp}_modelcombine"] = _gmax(_maxdiff(mb(xx), base), dev)
                    if st and st[0].get("fc_compute") != comp:
                        row[f"{dt_name}_{pol}_{comp}_ran"] = st[0].get("fc_compute")
        out[f"T{T}"] = row
    return out


def graph_check(ctx, E=16, H=64, I=32, k=4, T=4, dtype=torch.bfloat16, n_inputs=4, depth=2):
    dev, R, rank = ctx.device, ctx.world, ctx.rank
    W13, W2, Wg = _weights(E, H, I, seed=2)
    p = pl.greedy_replicate(np.random.default_rng(1).gamma(0.5, size=E) + 0.01, R, R)
    res = {}
    for pol in ("primary", "lookup", "whole_uniform", "round_robin"):
        try:
            layers = [_layer(ctx, p, W13, W2, Wg, k, pol, "fixedcap", dtype, stats=False) for _ in range(depth)]
            g, xs, ys, diffs = capture(ctx, layers, T, H, dtype)
            for i in range(n_inputs):
                torch.manual_seed(500 + 10 * rank + i)
                xin = torch.randn(T, H, device=dev, dtype=dtype)
                step = 3 + i
                xs.copy_(xin)
                ctx.fc_step.fill_(step)
                g.replay()
                torch.cuda.synchronize()
                ctx.fc_rows, ctx.step = T, step
                ctx.fc_step = None
                ref = xin
                for m in layers:
                    ref = m(ref)
                ctx.fc_step = torch.full((), step, dtype=torch.long, device=dev)
                ctx.fc_rows = None
                diffs.append(_maxdiff(ys, ref))
            res[pol] = dict(ok=True, max_abs_diff=_gmax(max(diffs), dev))
        except Exception as e:  # report, do not abort the smoke job
            res[pol] = dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
        finally:
            ctx.fc_rows, ctx.fc_step = None, None
    return res


def layergraph_check(ctx, E=16, H=64, I=32, k=4, dtype=torch.bfloat16, steps=12):
    """fixedcap graph=True (per-layer capture per capacity, replay) against eager fixedcap: uneven and empty
    batches, padding masks, a placement migration in the middle (graphs must be recaptured)."""
    dev, R, rank = ctx.device, ctx.world, ctx.rank
    W13, W2, Wg = _weights(E, H, I, seed=4)
    rng = np.random.default_rng(3)
    load = rng.gamma(0.5, size=E) + 0.01
    p = pl.greedy_replicate(load, R, R)
    res = {}
    for pol, comp in (("primary", "dense"), ("lookup", "dense"), ("lookup", "fold"), ("whole_uniform", "dense")):
        try:
            me = _layer(ctx, p, W13, W2, Wg, k, pol, "fixedcap", dtype, compute=comp, round="pow2")
            mg = _layer(ctx, p, W13, W2, Wg, k, pol, "fixedcap", dtype, compute=comp, round="pow2", graph=True)
            diffs, stats_equal, captured = [], True, 0
            for step in range(steps):
                ctx.step = step
                Ts = [(3 * step + r) % 9 for r in range(R)]
                ctx.fc_rows = max(Ts)
                torch.manual_seed(900 + 17 * step + rank)
                x = torch.randn(Ts[rank], H, device=dev, dtype=dtype)
                ctx.valid = (torch.rand(Ts[rank], device=dev) > 0.3) if step % 4 == 3 else None
                ye, yg = me(x), mg(x)
                ctx.valid = None
                diffs.append(_maxdiff(ye, yg))
                se, sg = read_stats([me]), read_stats([mg])
                keys = ("tokens", "recv", "sent_remote", "recv_remote", "slot_counts")
                stats_equal &= all(se[0].get(kk) == sg[0].get(kk) for kk in keys)
                if step == steps // 2:
                    captured += len(mg.__dict__.get("_fc_graphs", {}))
                    new = pl.align_slots(p, pl.greedy_replicate(np.roll(load, 5), R, R).with_version(7))
                    for mm in (me, mg):
                        st_, info = mm.stage(new)
                        mm.commit(st_)
            captured += len(mg.__dict__.get("_fc_graphs", {}))
            res[f"{pol}-{comp}"] = dict(ok=True, max_abs_diff=_gmax(max(diffs), dev), stats_equal=bool(_gmax(float(not stats_equal), dev) == 0),
                                        graphs_captured=captured)
        except Exception as e:
            res[f"{pol}-{comp}"] = dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
        finally:
            ctx.valid, ctx.fc_rows = None, None
    return res


def capture(ctx, layers, T, H, dtype):
    """Capture ``layers`` applied in sequence to a static input of T rows. Returns (graph, x, y, [])."""
    dev = ctx.device
    ctx.fc_rows = T
    ctx.fc_step = torch.zeros((), dtype=torch.long, device=dev)
    xs = torch.zeros(T, H, device=dev, dtype=dtype)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):  # warm up kernels, allocator and the NCCL communicator outside capture
            y = xs
            for m in layers:
                y = m(y)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):  # the NCCL watchdog thread keeps querying events
        y = xs
        for m in layers:
            y = m(y)
    torch.cuda.synchronize()
    for m in layers:
        m.stats.clear()
    return g, xs, y, []


# ------------------------------------------------------------------------------------------------

ARMS = [("ep-primary", "primary", "ep", {}), ("v2-primary-auto", "v2", "ep", {}),
        ("fc-primary", "primary", "fixedcap", {}), ("fc-lookup", "lookup", "fixedcap", {}),
        ("fc-whole_uniform", "whole_uniform", "fixedcap", {}),
        ("fc-primary-grouped", "primary", "fixedcap", dict(compute="grouped")),
        ("fc-lookup-grouped", "lookup", "fixedcap", dict(compute="grouped")),
        ("fc-primary-fold", "primary", "fixedcap", dict(compute="fold")), ("fc-lookup-fold", "lookup", "fixedcap", dict(compute="fold")),
        ("fc-lookup-bf16combine", "lookup", "fixedcap", dict(combine_dtype="model")),
        ("fc-lookup-fold-bf16combine", "lookup", "fixedcap", dict(compute="fold", combine_dtype="model")),
        ("fc-lookup-layergraph", "lookup", "fixedcap", dict(graph=True)),
        ("fc-lookup-fold-layergraph", "lookup", "fixedcap", dict(compute="fold", graph=True))]


def _pct(v):
    v = np.asarray(v, float)
    return dict(p50=float(np.percentile(v, 50)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
                mean=float(v.mean()), n=int(len(v)))


def bench(ctx, Ts=(1, 4, 16, 64), iters=200, warm=20, depth=8, extra=16, small=False):
    dev, R, rank = ctx.device, ctx.world, ctx.rank
    E, H, I, k = (16, 64, 32, 4) if small else (128, 2048, 768, 8)
    extra = R if small else extra
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    W13, W2, Wg = _weights(E, H, I, seed=3)
    load = np.random.default_rng(2).gamma(0.5, size=E) + 0.01
    p = pl.greedy_replicate(load, R, extra) if (E + extra) % R == 0 else pl.uniform(E, R, 0)
    out = dict(shape=dict(E=E, H=H, I=I, k=k, extra=extra, S=p.S, depth=depth, iters=iters), T={})
    for T in Ts:
        torch.manual_seed(7 + rank + 100 * T)
        xs = [torch.randn(T, H, device=dev, dtype=dt) for _ in range(8)]
        rowT = {}
        for name, pol, ex, fc in ARMS:
            m = _layer(ctx, p, W13, W2, Wg, k, pol, ex, dt, **fc)
            try:
                rowT[name] = _time_arm(ctx, [m] * depth, xs, iters, warm, use_rows=(ex == "fixedcap"), T=T)
            except Exception as e:
                rowT[name] = dict(error=f"{type(e).__name__}: {e}")
            del m
            _sync(dev, free=True)
        # fixedcap primary and lookup replayed from one CUDA graph of `depth` layer calls
        graphs = (("fc-primary-graph", "primary", "dense"), ("fc-lookup-graph", "lookup", "dense"), ("fc-lookup-fold-graph", "lookup", "fold"))
        for name, pol, comp in (graphs if dev.type == "cuda" else ()):
            try:
                m = _layer(ctx, p, W13, W2, Wg, k, pol, "fixedcap", dt, stats=False, compute=comp)
                g, xg, _, _ = capture(ctx, [m] * depth, T, H, dt)
                rowT[name] = _time_graph(ctx, g, xg, xs, iters, warm, depth)
            except Exception as e:
                rowT[name] = dict(error=f"{type(e).__name__}: {e}")
            finally:
                ctx.fc_rows, ctx.fc_step = None, None
            _sync(dev, free=True)
        out["T"][str(T)] = rowT
        if rank == 0:
            print(f"bench T={T}", json.dumps({a: {kk: v.get(kk) for kk in ("gpu_ms", "wall_ms")} if "gpu_ms" in v else v
                                              for a, v in rowT.items()}, default=str)[:3000], flush=True)
    return out


def _time_arm(ctx, layers, xs, iters, warm, use_rows, T):
    ctx.fc_rows = T if use_rows else None  # the serving loops agree on rows once per step
    gpu, wall, enq = [], [], []
    try:
        for it in range(warm + iters):
            x = xs[it % len(xs)]
            dist.barrier()
            _sync(ctx.device)
            a, b = _Ev(ctx.device), _Ev(ctx.device)
            t0 = time.perf_counter()
            a.record()
            for m in layers:
                m(x)
            te = time.perf_counter()  # host enqueue time (the default path blocks inside on its host sync)
            b.record()
            _sync(ctx.device)
            t1 = time.perf_counter()
            if it >= warm:
                gpu.append(a.elapsed_time(b) / len(layers))
                wall.append((t1 - t0) * 1e3 / len(layers))
                enq.append((te - t0) * 1e3 / len(layers))
            for m in layers:
                m.stats.clear()
        # phase breakdown with detail timers (separate pass: the timers add events and host timestamps)
        ctx.profile_detail, ctx.sync_count, ctx.phase_sink = True, 0, []
        for it in range(min(iters, 50)):
            layers[0](xs[it % len(xs)])
        read_stats([layers[0]])
        sink, syncs = ctx.phase_sink, ctx.sync_count
    finally:
        ctx.profile_detail, ctx.phase_sink, ctx.fc_rows = False, None, None
    gp, hp = {}, {}
    for rec in sink:
        d = rec.get("ms_detail") or {}
        for kk, v in d.get("gpu", {}).items():
            gp.setdefault(kk, []).append(v)
        for kk, v in d.get("host", {}).items():
            hp.setdefault(kk, []).append(v)
    return dict(gpu_ms=_pct(gpu), wall_ms=_pct(wall), enqueue_ms=_pct(enq), syncs_per_call=syncs / max(len(sink), 1),
                phases_gpu_ms={kk: float(np.mean(v)) for kk, v in gp.items()},
                phases_host_ms={kk: float(np.mean(v)) for kk, v in hp.items()})


def _time_graph(ctx, g, xg, xs, iters, warm, depth):
    gpu, wall = [], []
    for it in range(warm + iters):
        xg.copy_(xs[it % len(xs)])
        ctx.fc_step.fill_(it)
        dist.barrier()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if it >= warm:
            gpu.append(a.elapsed_time(b) / depth)
            wall.append((t1 - t0) * 1e3 / depth)
    return dict(gpu_ms=_pct(gpu), wall_ms=_pct(wall), syncs_per_call=0.0)


# ------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="fewer iterations (CI smoke)")
    ap.add_argument("--skip", default="", help="comma list of sections to skip: equivalence,graph,bench")
    ap.add_argument("--Ts", default="1,4,16,64")
    ap.add_argument("--cpu", action="store_true", help="dry run on CPU with gloo and small shapes (no graph section)")
    a = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if a.cpu:
        dev = torch.device("cpu")
        dist.init_process_group("gloo", rank=rank, world_size=world)
    else:
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
        dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    ctx = EPContext(rank, world, dev)
    skip = set(filter(None, a.skip.split(",")))
    res = dict(world=world, device=torch.cuda.get_device_name(dev) if not a.cpu else "cpu", torch=torch.__version__,
               cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
               nccl=".".join(map(str, torch.cuda.nccl.version())) if not a.cpu else None)
    if a.cpu:
        skip.add("graph")  # layergraph runs eagerly on CPU (checks the harness, not capture)
    t0 = time.time()
    with torch.inference_mode():
        for sec, fn in (("equivalence", lambda: equivalence(ctx)), ("graph", lambda: graph_check(ctx)),
                        ("layergraph", lambda: layergraph_check(ctx)),
                        ("bench", lambda: bench(ctx, Ts=tuple(int(t) for t in a.Ts.split(",")),
                                                iters=50 if a.quick else 200, warm=10 if a.quick else 20, small=a.cpu))):
            if sec in skip:
                continue
            ts = time.time()
            try:
                res[sec] = fn()
            except Exception as e:
                res[sec] = dict(error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:])
            res[f"{sec}_s"] = time.time() - ts
            if rank == 0:
                print(f"== {sec} done in {res[f'{sec}_s']:.1f}s", json.dumps(res[sec], default=str)[:4000], flush=True)
                with open(a.out, "w") as f:
                    json.dump(res, f, indent=1, default=str)
    res["total_s"] = time.time() - t0
    if rank == 0:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=str)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
