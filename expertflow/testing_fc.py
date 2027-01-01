"""Multi-process CPU (gloo) checks of the opt-in fixedcap execution path (expertflow/fixedcap.py).

Tolerances (float32 layers, float64 references):
  * against the dense float64 reference: rtol = atol = 1e-4 (the existing EP tests use the same);
  * against the existing EP path and across replica policies: max abs difference <= 1e-5. The paths
    compute the same expert outputs and the same fp32 gate products; only the grouping of the fp32
    sum differs (per destination rank first), which changes results by a few fp32 ulps.
  * bfloat16: difference to the existing EP bf16 path bounded by 4 bf16 ulps of the output scale.
"""
from __future__ import annotations

import os
import socket
import traceback

import numpy as np
import torch
import torch.distributed as dist

from . import placement as pl
from . import reference as ref
from .ep import EPContext, EPMoE, read_stats
from .fixedcap import COUNT_FREE, agree_rows
from .replica_lookup import build_lookup
from .whole_expert import tuple_table

E, H, I = 8, 16, 8
FC_POLICIES = COUNT_FREE


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    W13 = torch.randn(E, 2 * I, H, generator=g, dtype=torch.float64) / 4
    W2 = torch.randn(E, H, I, generator=g, dtype=torch.float64) / 4
    Wg = torch.randn(E, H, generator=g, dtype=torch.float64)
    return W13, W2, Wg


def layer(ctx, p, W, k, policy="primary", exec_="fixedcap", dtype=torch.float32, **fc):
    W13, W2, Wg = W
    s = p.slots[ctx.rank]
    w13 = torch.stack([W13[e] if e >= 0 else torch.zeros_like(W13[0]) for e in s]).to(dtype)
    w2 = torch.stack([W2[e] if e >= 0 else torch.zeros_like(W2[0]) for e in s]).to(dtype)
    return EPMoE(0, ctx, Wg.to(dtype), p, w13, w2, k, True, policy=policy, exec=exec_, fixedcap=fc or None)


def dense(x, W, k):
    W13, W2, Wg = W
    idx, w = ref.router_np(x.double().numpy(), Wg.numpy(), k)
    return torch.as_tensor(ref.dense_moe(x.double().numpy(), idx, w, W13.numpy(), W2.numpy()))


def hot_placement(world):
    """Expert 0 on every rank (world copies), expert 1 on two ranks: more than two replicas."""
    if world == 1:
        return pl.Placement(np.arange(E)[None], E)
    rows = [[0] for _ in range(world)]
    rest = list(range(1, E)) + [1]
    S = 1 + -(-len(rest) // world)
    for i, e in enumerate(rest):
        r = i % world
        if e in rows[r]:
            r = (r + 1) % world
        rows[r].append(e)
    rows = [r + [-1] * (S - len(r)) for r in rows]
    return pl.Placement(np.array(rows), E)


def _close(a, b, tol):
    d = float((a.double() - b.double()).abs().max()) if a.numel() else 0.0
    assert d <= tol, f"max abs diff {d} > {tol}"
    return d


def _gather(t, world):
    out = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(out, t)
    return out


def worker(rank, world, port, result_q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        dist.init_process_group("gloo", rank=rank, world_size=world)
        torch.manual_seed(100 + rank)
        ctx = EPContext(rank, world, torch.device("cpu"))
        W = weights()
        checks = []
        rng = np.random.default_rng(0)
        load = rng.gamma(0.5, size=E) + 0.01
        places = dict(greedy=pl.greedy_replicate(load, world, world if world > 1 else 0), hot=hot_placement(world))
        for pname, p in places.items():
            for k in (2, 4):
                for Ts in ([5, 0, 7, 1], [1, 1, 1, 1], [0, 0, 0, 0], [3, 3, 3, 3]):
                    T = Ts[rank % 4]
                    x = torch.randn(T, H)
                    want = dense(x, W, k)
                    base = layer(ctx, p, W, k, "primary", "ep")(x)
                    outs = {}
                    for pol in FC_POLICIES:
                        m = layer(ctx, p, W, k, pol)
                        for step in range(2):
                            ctx.step = step
                            got = m(x)
                            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)
                            _close(got, base, 1e-5)
                            outs[(pol, step)] = got
                        st = read_stats([m])
                        assert [s["tokens"] for s in st] == [T, T], st
                        assert all(s.get("exec") == "fixedcap" for s in st)
                        assert m.fc_fallbacks == 0 and getattr(m, "_fc_agreed_syncs", 0) == (2 if world > 1 else 0)
                        # every rank's received load equals what the senders addressed to it
                        tot = torch.tensor([sum(s["recv"] for s in st), 2 * T * k])
                        dist.all_reduce(tot)
                        assert int(tot[0]) == int(tot[1]), tot
                        for s in st:
                            assert s["recv"] == sum(s["slot_counts"]) and s["recv_remote"] <= s["recv"]
                    for comp in ("fold",):  # other compute variants, same tolerances
                        got = layer(ctx, p, W, k, "lookup", compute=comp)(x)
                        torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)
                        _close(got, base, 1e-5)
                    for key, o in outs.items():  # replica choice does not change the result
                        _close(o, outs[("primary", 0)], 1e-5)
                    checks.append(f"{pname}/k{k}/T{Ts}")
        p = places["hot"]
        k = 4
        x = torch.randn([5, 2, 7, 1][rank % 4], H)
        want = dense(x, W, k)
        # loop-provided agreement (no per-layer sync), exact and pow2 capacity
        for rnd in ("exact", "pow2"):
            m = layer(ctx, p, W, k, "lookup", round=rnd)
            ctx.fc_rows = 7
            got = m(x)
            ctx.fc_rows = None
            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)
            assert getattr(m, "_fc_agreed_syncs", 0) == 0
            assert read_stats([m])[0]["cap"] == (7 if rnd == "exact" else 8)
        m = layer(ctx, p, W, k, "lookup", graph=True)  # graph replay is CUDA only: on CPU the eager path runs
        ctx.fc_rows = 7
        torch.testing.assert_close(m(x).double(), want, rtol=1e-4, atol=1e-4)
        ctx.fc_rows = None
        checks.append("fc_rows")
        # fc_rows smaller than the local rows is a caller error (raised on every rank before any collective)
        m = layer(ctx, p, W, k)
        ctx.fc_rows = 1
        try:
            m(torch.randn(3, H))
            raise AssertionError("fc_rows < rows accepted")
        except RuntimeError as e:
            assert "fc_rows" in str(e)
        ctx.fc_rows = None
        checks.append("fc_rows_error")
        # above max_tokens every rank falls back to the existing path with the same chooser
        for pol in ("primary", "lookup", "whole_uniform"):
            m = layer(ctx, p, W, k, pol, max_tokens=2)
            got = m(x)
            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)
            assert m.fc_fallbacks == 1
            st = read_stats([m])
            assert "exec" not in st[0]
        checks.append("fallback")
        # padding mask: invalid rows (even NaN) never reach valid rows and come back as exact zeros
        for pol in ("primary", "lookup"):
            m = layer(ctx, p, W, k, pol)
            xb = torch.randn(2, 3, H)
            mask = torch.tensor([1, 1, 0, 1, 0, 0], dtype=torch.bool)
            xb.view(-1, H)[~mask] = float("nan")
            ctx.valid = mask
            out = m(xb).reshape(-1, H)
            st = read_stats([m])
            ctx.valid = None
            torch.testing.assert_close(out[mask].double(), dense(xb.reshape(-1, H)[mask], W, k), rtol=1e-4, atol=1e-4)
            assert (out[~mask] == 0).all() and torch.isfinite(out).all()
            assert st[0]["tokens"] == 3
            tot = torch.tensor([st[0]["recv"], 3 * k])
            dist.all_reduce(tot)
            assert int(tot[0]) == int(tot[1])
        checks.append("mask")
        # count accumulation ignores padding
        m = layer(ctx, p, W, k)
        m.count_acc = torch.zeros(E, dtype=torch.long)
        ctx.valid = mask
        m(xb.nan_to_num(0.0))
        ctx.valid = None
        _, idx = m.route(xb.reshape(-1, H)[mask])
        assert torch.equal(m.count_acc, torch.bincount(idx.reshape(-1), minlength=E))
        checks.append("count_acc")
        # decisions: whole_uniform tables identical on every rank; receiver slot counts match the senders'
        m = layer(ctx, p, W, k, "whole_uniform")
        assert all(torch.equal(t, m.disp.table) for t in _gather(m.disp.table, world))
        assert np.array_equal(m.disp.table.numpy(), tuple_table(p))
        for pol in ("primary", "lookup", "whole_uniform", "round_robin"):
            m = layer(ctx, p, W, k, pol)
            ctx.record_routes = True
            m(x)
            ctx.record_routes = False
            st = read_stats([m])[0]
            n = torch.tensor([x.shape[0]])
            M = 8
            pad_t = torch.full((M, k), -1, dtype=torch.long)
            pad_d = torch.full((M, k), -1, dtype=torch.long)
            pad_t[:x.shape[0]], pad_d[:x.shape[0]] = torch.as_tensor(st["topk"]), torch.as_tensor(st["dst"])
            T_all, D_all, N_all = _gather(pad_t, world), _gather(pad_d, world), _gather(n, world)
            exp = np.zeros(p.S, np.int64)
            for tt, dd, nn in zip(T_all, D_all, N_all):
                tt, dd = tt[:int(nn)].numpy().ravel(), dd[:int(nn)].numpy().ravel()
                assert p.holds()[tt, dd].all()  # every assignment goes to a rank holding its expert
                for e in tt[dd == rank]:
                    exp[int(np.flatnonzero(p.slots[rank] == e)[0])] += 1
            assert st["slot_counts"] == exp.tolist(), (pol, st["slot_counts"], exp)
        checks.append("decisions")
        # placement change: stage + commit rebuilds the chooser tables (and the fold weight copy); outputs unchanged
        m = layer(ctx, p, W, k, "lookup", compute="fold")
        torch.testing.assert_close(m(x).double(), want, rtol=1e-4, atol=1e-4)
        new = pl.align_slots(p, pl.greedy_replicate(np.roll(load, 3), world, world if world > 1 else 0).with_version(5))
        staged, info = m.stage(new)
        assert staged is not None and info["ok"]
        m.commit(staged)
        assert m.disp.p is new and np.array_equal(m.disp.table.numpy(), build_lookup(new, rank))
        torch.testing.assert_close(m(x).double(), want, rtol=1e-4, atol=1e-4)
        m.placement = new.with_version(6)  # a stale chooser is rebuilt before use
        m(x)
        assert m.disp.p is m.placement
        checks.append("placement")
        # policy switching: ep <-> fixedcap, count-based policies rejected under fixedcap
        m = layer(ctx, p, W, k, "primary", "ep")
        assert m.fc is None
        m.set_policy(policy="lookup", exec="fixedcap", fixedcap={"max_tokens": 16})
        assert m.fc is not None and m.fc.max_tokens == 16 and ctx.fixedcap
        torch.testing.assert_close(m(x).double(), want, rtol=1e-4, atol=1e-4)
        m.set_policy(policy="hash")  # no exec keys: stays fixedcap
        assert m.fc is not None
        try:
            m.set_policy(policy="waterfill")
            raise AssertionError("waterfill accepted under fixedcap")
        except ValueError:
            pass
        m.set_policy(policy="waterfill", exec="ep")
        assert m.fc is None and not ctx.fixedcap
        torch.testing.assert_close(m(x).double(), want, rtol=1e-4, atol=1e-4)
        checks.append("set_policy")
        # agree_rows without fc_rows: one all-reduce, identical value everywhere
        m = layer(ctx, p, W, k)
        g = agree_rows(m, x.shape[0])
        assert all(int(v) == g for v in _gather(torch.tensor([g]), world)) and g == max([5, 2, 7, 1][:world] if world > 1 else [5])
        checks.append("agree")
        # bfloat16: at the level of bf16 rounding of the existing path
        Wb = tuple(w.to(torch.bfloat16).double() for w in W)
        xb16 = x.to(torch.bfloat16)
        eb = layer(ctx, p, Wb, k, "primary", "ep", dtype=torch.bfloat16)(xb16)
        for pol, comp in (("primary", "dense"), ("lookup", "dense"), ("whole_uniform", "dense"), ("lookup", "fold")):
            for cd in ("float32", "model"):
                fb = layer(ctx, p, Wb, k, pol, dtype=torch.bfloat16, combine_dtype=cd, compute=comp)(xb16)
                scale = float(eb.float().abs().max()) if eb.numel() else 1.0
                _close(fb, eb, 4 * scale * 2 ** -7)
        checks.append("bf16")
        dist.barrier()
        result_q.put((rank, "ok", checks))
    except Exception:
        result_q.put((rank, "fail", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_local(world=2, port=None):
    import torch.multiprocessing as mp
    c = mp.get_context("spawn")
    q = c.Queue()
    port = port or free_port()
    procs = [c.Process(target=worker, args=(r, world, port, q)) for r in range(world)]
    for pr in procs:
        pr.start()
    res = [q.get(timeout=900) for _ in procs]
    for pr in procs:
        pr.join(60)
    return sorted(res)
