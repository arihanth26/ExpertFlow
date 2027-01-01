"""Dispatch-decision microbenchmarks on one device (no collectives; those are in v2/topology.py).

For each replica budget, token count and policy: time of the replica decision alone ("decide") and of
decision + send-buffer packing ("decide_pack"), kernel launches per call, and host syncs per call.
V1 policies run through the V1 TorchDispatcher + V1 pack (key, stable sort, bincount, gather); V2
modes through FusedDispatch with the torch and Triton backends. Host table refresh time (48 layers)
is measured separately. Routing is synthetic (Zipf over experts, labeled synthetic in the output).

    python -m expertflow.v2.microbench --out mb.json                  # GPU defaults
    python -m expertflow.v2.microbench --device cpu --quick --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings

import numpy as np
import torch

from .. import placement as pl
from ..dispatch import TorchDispatcher
from ..kernels import FusedDispatch, triton_available
from . import core


def synth(rng, E, R, T, k, zipf=1.1):
    pr = 1.0 / np.arange(1, E + 1) ** zipf
    pr = rng.permutation(pr / pr.sum())
    # per-rank top-k without replacement via Gumbel top-k (fast for large T)
    g = rng.gumbel(size=(R, T, E)).astype(np.float32) + np.log(pr)[None, None].astype(np.float32) if R * T * E <= 2**26 else None
    if g is None:
        ids = np.stack([np.stack([rng.choice(E, k, replace=False, p=pr) for _ in range(T)]) for _ in range(R)])
    else:
        ids = np.argpartition(-g, k, axis=2)[..., :k]
    return ids.reshape(R, T * k).astype(np.int64), pr


class Clock:
    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"

    def time(self, fn, reps, warm=3):
        for _ in range(warm):
            fn()
        if self.cuda:
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            t0 = time.perf_counter()
            s.record()
            for _ in range(reps):
                fn()
            e.record()
            host = (time.perf_counter() - t0) / reps * 1e3
            torch.cuda.synchronize()
            return s.elapsed_time(e) / reps, host
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        ms = (time.perf_counter() - t0) / reps * 1e3
        return ms, ms


def count_kernels(fn, device):
    """CUDA kernels launched by one call (torch profiler); None when unavailable."""
    if torch.device(device).type != "cuda":
        return None
    try:
        from torch.profiler import ProfilerActivity, profile
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    except Exception:  # noqa: BLE001
        return None


def count_syncs(fn, device):
    if torch.device(device).type != "cuda":
        return None
    try:
        torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fn()
        return sum(1 for x in w if "synchroniz" in str(x.message).lower())
    finally:
        torch.cuda.set_sync_debug_mode(0)


def bench_config(dev, rng, E, R, k, budget, T, H, policies, backends, reps, clock, pack_max):
    p = pl.greedy_replicate(rng.gamma(0.5, size=E) + 1e-3, R, budget) if budget else pl.uniform(E, R, 0)
    ids_all, _ = synth(rng, E, R, T, k)
    C = torch.as_tensor(np.stack([np.bincount(x, minlength=E) for x in ids_all]), device=dev)
    rank = 0
    ids = torch.as_tensor(ids_all[rank], device=dev)
    N = ids.numel()
    S = p.S
    nbytes = N * H * 2
    do_pack = nbytes <= pack_max
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32) if do_pack else None
    tok_index = torch.arange(T, device=dev).repeat_interleave(k)
    rows = []

    def add(name, backend, fn_decide, fn_pack):
        r = dict(policy=name, backend=backend, E=E, R=R, k=k, budget=budget, S=S, T=T, N=N)
        r["decide_ms"], r["decide_host_ms"] = clock.time(fn_decide, reps)
        r["decide_kernels"] = count_kernels(fn_decide, dev)
        r["decide_syncs"] = count_syncs(fn_decide, dev)
        if do_pack:
            r["decide_pack_ms"], r["decide_pack_host_ms"] = clock.time(fn_pack, reps)
            r["decide_pack_kernels"] = count_kernels(fn_pack, dev)
        rows.append(r)

    # V1 policies (V1 code, unchanged)
    for pol in [q for q in policies if q.startswith("v1:")]:
        name = pol[3:]
        base, info = (name.split("-") + ["global"])[:2]
        disp = TorchDispatcher(p, dev, policy=base, info=info, rounds=8)
        CC = C if info in ("global", "stale") else None

        def dec(disp=disp, CC=CC):
            return disp.choose(ids, rank, 3, CC, token_index=tok_index)

        def dec_pack(disp=disp, CC=CC):
            dst, slot, _ = disp.choose(ids, rank, 3, CC, token_index=tok_index)
            key = dst * S + slot
            order = torch.sort(key, stable=True).indices
            sx = x[tok_index[order]]
            cnt = torch.bincount(key, minlength=R * S)
            return sx, cnt
        add(pol, "torch", dec, dec_pack)
    # V2 fused modes
    rr, _, n, _ = core.padded_tables(p)
    Hc = C.cpu().numpy()[None].astype(float)
    j, _ = core.consolidate_tables(Hc, rr[None], n[None], core.CostParams())
    w = core.split_tables(Hc, rr[None], n[None], R)[0]
    jt, wt = torch.as_tensor(j[0], device=dev), torch.as_tensor(w, device=dev)
    ctot = C.sum(0)
    offs = (C.cumsum(0) - C)[rank]
    for be in backends:
        fd = FusedDispatch(p, dev, backend=be)
        for pol in [q for q in policies if q.startswith("v2:")]:
            name = pol[3:]
            if name == "primary":
                pa = lambda loc, fd=fd: fd.plan("primary", loc, piggy=False)
            elif name == "remap":
                pa = lambda loc, fd=fd: fd.plan("index", loc, table=jt, piggy=True)
            elif name == "split":
                pa = lambda loc, fd=fd: fd.plan("weights", loc, table=wt, piggy=True)
            elif name == "waterfill-local":
                pa = lambda loc, fd=fd: fd.plan("alloc", loc, rounds=1)
            elif name == "waterfill-global":
                pa = lambda loc, fd=fd: fd.plan("alloc", loc, ctot=ctot, offs=offs, rounds=1)
            else:
                raise ValueError(pol)
            gl = name == "waterfill-global"

            def dec(pa=pa, fd=fd, gl=gl):
                loc = torch.bincount(ids, minlength=E)
                cumA, _, start = pa(loc)
                return fd.assign(ids, offs if gl else None, cumA, start, k)

            def dec_pack(dec=dec):
                return x[dec()[1]]
            add(pol, be, dec, dec_pack)
    return rows


def bench_refresh(rng, E, R, L, budget, modes=("remap", "remap_local", "split", "gate"), reps=5):
    ps = [pl.greedy_replicate(rng.gamma(0.5, size=E) + 1e-3, R, budget) for _ in range(L)]
    rr, n, holds = core.stack_layer_tables(ps)
    Hc = np.stack([rng.multinomial(128, rng.dirichlet(np.full(E, 0.3)), size=R) for _ in range(L)]).astype(float)
    cp = core.CostParams()
    out = []
    for m in modes:
        def f(m=m):
            if m == "remap":
                core.consolidate_tables(Hc, rr, n, cp)
            elif m == "remap_local":
                j, c = core.consolidate_tables(Hc, rr, n, cp)
                core.local_preference(Hc, rr, holds, j, cp, c)
            elif m == "split":
                core.split_tables(Hc, rr, n, R)
            else:
                core.gate_coefficients(Hc, rr, n, R, cp)
        f()
        t0 = time.perf_counter()
        for _ in range(reps):
            f()
        out.append(dict(mode=m, layers=L, budget=budget, E=E, R=R, host_ms=(time.perf_counter() - t0) / reps * 1e3))
    return out


V1_POLICIES = ["v1:primary", "v1:hash", "v1:round_robin", "v1:local", "v1:waterfill-global", "v1:waterfill-local", "v1:waterfill-stale"]
V2_POLICIES = ["v2:primary", "v2:remap", "v2:split", "v2:waterfill-local", "v2:waterfill-global"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--E", type=int, default=128)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--H", type=int, default=2048)
    ap.add_argument("--tokens", default="128,256,512,1024,2048,4096,8192,16384,32768,65536")
    ap.add_argument("--budgets", default="0,8,16,32,64")
    ap.add_argument("--backends", default="torch,triton")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--pack-max-bytes", type=float, default=2**30)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--quick", action="store_true", help="tiny CPU smoke configuration")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        if dev.index is None:  # set_device needs an explicit index
            dev = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(dev)
    tokens = [int(t) for t in a.tokens.split(",")]
    budgets = [int(b) for b in a.budgets.split(",")]
    backends = [b for b in a.backends.split(",") if b == "torch" or triton_available(dev)]
    reps = a.reps
    if a.quick:
        tokens, budgets, reps, a.E, a.layers = [16, 64], [0, 8], 2, 32, 4
    rng = np.random.default_rng(a.seed)
    clock = Clock(dev)
    rows, refresh = [], []
    t_start = time.time()
    for b in budgets:
        for T in tokens:
            if (a.E + b) % a.R:
                continue
            rows += bench_config(dev, rng, a.E, a.R, a.k, b, T, a.H, V1_POLICIES + V2_POLICIES, backends,
                                 max(3, reps if T <= 8192 else reps // 5), clock, a.pack_max_bytes)
            print(f"budget={b} T={T} done ({time.time() - t_start:.0f}s)", flush=True)
        if b:
            refresh += bench_refresh(rng, a.E, a.R, a.layers, b)
    meta = dict(device=str(dev), name=torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor(),
                torch=torch.__version__, triton=__import__("triton").__version__ if "triton" in backends else None,
                host=platform.node(), workload="synthetic Zipf(1.1) routing, rank 0 of R, global counts from all R synthetic ranks",
                cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"), seconds=time.time() - t_start)
    res = dict(meta=meta, rows=rows, refresh=refresh)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f)
    return res


if __name__ == "__main__":
    main()
