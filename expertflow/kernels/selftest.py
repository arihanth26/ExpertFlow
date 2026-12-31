"""Compare FusedDispatch (Triton or torch backend) with the NumPy reference on many shapes.

    python -m expertflow.kernels.selftest --backend triton --device cuda
    TRITON_INTERPRET=1 python -m expertflow.kernels.selftest --backend triton --device cpu --quick

Exit code 0 when every case matches exactly.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from .. import placement as pl
from ..v2 import core


def make_case(rng, E, R, extra, T, k, skew="zipf"):
    load = rng.gamma(0.5, size=E) + 1e-3
    p = pl.greedy_replicate(load, R, extra) if extra or R > 1 else pl.uniform(E, R, 0)
    if skew == "zipf":
        pr = 1.0 / np.arange(1, E + 1) ** 1.1
        pr = rng.permutation(pr / pr.sum())
    elif skew == "one":
        pr = np.full(E, 1e-6)
        pr[rng.integers(E)] = 1.0
        pr /= pr.sum()
    else:
        pr = np.full(E, 1.0 / E)
    topk = np.stack([rng.choice(E, k, replace=False, p=pr) for _ in range(T)]) if T else np.zeros((0, k), np.int64)
    return p, topk.astype(np.int64)


def check_case(p, ids_by_rank, k, kind, backend, device, rounds=1, rng=None):
    """ids_by_rank: list of flat id arrays (one per source rank). Returns list of mismatch strings."""
    R, S, E = p.R, p.S, p.num_experts
    rr, rs, n, keyinv = core.padded_tables(p)
    M = rr.shape[1]
    C = np.stack([np.bincount(x, minlength=E) for x in ids_by_rank]).astype(np.int64)
    fd = __import__("expertflow.kernels", fromlist=["FusedDispatch"]).FusedDispatch(p, device, backend=backend)
    bad = []
    rng = rng or np.random.default_rng(0)
    w = rng.integers(0, 5, (E, M)) * (rr >= 0)
    w[w.sum(1) == 0, 0] = 1
    j = np.array([rng.integers(0, n[e]) for e in range(E)], np.int64)
    for r in range(R):
        ids = ids_by_rank[r]
        refk = {"alloc_global": "alloc_global", "alloc_local": "alloc_local", "weights": "weights", "index": "index",
                "primary": "primary"}[kind]
        ref = core.plan_ref(refk, ids, r, R, S, k, rr, rs, n, keyinv, C=C, w=w, j=j, rounds=rounds)
        t = lambda a: torch.as_tensor(np.asarray(a, np.int64), device=device)
        local = t(C[r])
        offs = None
        if kind == "alloc_global":
            cumA, pay, start = fd.plan("alloc", local, ctot=t(C.sum(0)), offs=t((np.cumsum(C, 0) - C)[r]), rounds=rounds, piggy=True)
            offs = t((np.cumsum(C, 0) - C)[r])
        elif kind == "alloc_local":
            cumA, pay, start = fd.plan("alloc", local, rounds=rounds, piggy=True)
        elif kind == "weights":
            cumA, pay, start = fd.plan("weights", local, table=t(w), piggy=True)
        elif kind == "index":
            cumA, pay, start = fd.plan("index", local, table=t(j), piggy=True)
        else:
            cumA, pay, start = fd.plan("primary", local, piggy=True)
        send_pos, src_tok, dst = fd.assign(t(ids), offs, cumA, start, k)
        got = dict(cumA=cumA, cnt=pay[:, :S].reshape(-1), start=start, send_pos=send_pos, src_tok=src_tok, dst=dst,
                   hist=pay[:, S:])
        want = dict(cumA=ref["cumA"], cnt=ref["cnt"], start=ref["start"], send_pos=ref["send_pos"], src_tok=ref["src_tok"],
                    dst=ref["dst"], hist=np.broadcast_to(C[r], (R, E)))
        for name in want:
            a = got[name].detach().cpu().numpy()
            b = np.asarray(want[name])
            if a.shape != b.shape or not np.array_equal(a, b):
                bad.append(f"{kind} rank={r} E={E} R={R} S={S} N={len(ids)} {name}: got {a.ravel()[:12]} want {b.ravel()[:12]}")
    return bad


def run(backend="triton", device="cuda", quick=False, seed=0):
    rng = np.random.default_rng(seed)
    configs = [(8, 4, 4, 2), (8, 2, 2, 2), (64, 8, 8, 8), (64, 4, 0, 6), (128, 8, 16, 8), (128, 8, 64, 8), (128, 1, 0, 8),
               (96, 8, 32, 4), (20, 5, 5, 3)]
    sizes = [0, 1, 3, 17, 33, 129, 1000, 4097]
    skews = ("zipf", "one", "uniform")
    rounds_list = (0, 1, 2)
    if quick:  # small enough for the Triton CPU interpreter
        configs, sizes, skews, rounds_list = [(8, 4, 4, 2), (64, 8, 8, 8), (20, 5, 5, 3)], [0, 3, 33], ("zipf",), (0, 1)
    kinds = ["alloc_global", "alloc_local", "weights", "index", "primary"]
    bad, n = [], 0
    for E, R, extra, k in configs:
        for T in sizes:
            for skew in skews:
                p, _ = make_case(rng, E, R, extra, 0, k)
                ids = [make_case(rng, E, R, extra, int(T + (r * 7) % 5), k, skew)[1].ravel() for r in range(R)]
                for kind in kinds:
                    for rounds in (rounds_list if kind.startswith("alloc") else (1,)):
                        bad += check_case(p, ids, k, kind, backend, device, rounds, rng)
                        n += 1
    return dict(cases=n, failures=bad[:50], n_fail=len(bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="triton")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    res = run(a.backend, a.device, a.quick)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["n_fail"] == 0 else 1)


if __name__ == "__main__":
    main()
