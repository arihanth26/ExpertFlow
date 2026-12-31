"""Multi-process CPU (gloo) checks of the V2 dispatch modes through the real EPMoE layer.

Every mode must reproduce the dense reference, every assignment must land on a rank holding a copy
of its (unchanged) logical expert, decisions must be deterministic, and modes that add a collective
conditionally (adaptive) must keep all ranks in step.
"""
from __future__ import annotations

import os
import traceback

import numpy as np
import torch
import torch.distributed as dist

from .. import placement as pl
from ..ep import EPContext, EPMoE, read_stats
from ..testing import E as E_TEST
from ..testing import H, K, _dense, _weights

# cost that forces the adaptive gate open (any positive saving beats zero overhead)
OPEN = dict(a_slot_us=0.0, b_tok_us=1.0, c_remote_us=0.0, gather_us=0.0, decide_us=0.0)
CLOSED = dict(a_slot_us=0.0, b_tok_us=1e-9, c_remote_us=0.0, gather_us=1e9, decide_us=1e9)

MODES = [
    dict(mode="primary"),
    dict(mode="waterfill", info="global"),
    dict(mode="waterfill", info="global", rounds=0),
    dict(mode="waterfill", info="local"),
    dict(mode="remap", info="prev"),
    dict(mode="remap", info="ema", alpha=0.3, refresh=2),
    dict(mode="remap_local", info="prev", cost=dict(c_remote_us=5.0, a_slot_us=0.0, b_tok_us=0.1)),
    dict(mode="split", info="ema"),
    dict(mode="adaptive", info="ema", cost=OPEN),
    dict(mode="adaptive", info="ema", cost=CLOSED, fallback="remap"),
    dict(mode="adaptive", info="prev", cost=OPEN, fallback="primary", margin=0.5),
    dict(mode="waterfill", info="global", compute="bmm"),
    dict(mode="remap", info="prev", compute="auto"),
    dict(mode="primary", compute="grouped"),
]


def _layer(ctx, p, W13, W2, Wg, v2, layer=0):
    s = p.slots[ctx.rank]
    w13 = torch.stack([W13[e] if e >= 0 else torch.zeros_like(W13[0]) for e in s]).float()
    w2 = torch.stack([W2[e] if e >= 0 else torch.zeros_like(W2[0]) for e in s]).float()
    return EPMoE(layer, ctx, Wg.float(), p, w13, w2, K, True, policy="v2", v2=dict(v2, backend="torch"))


def worker(rank, world, port, result_q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        dist.init_process_group("gloo", rank=rank, world_size=world)
        torch.manual_seed(200 + rank)
        ctx = EPContext(rank, world, torch.device("cpu"))
        W13, W2, Wg = _weights()
        extra = world if world > 1 else 0
        rng = np.random.default_rng(0)
        load = rng.gamma(0.5, size=E_TEST) + 0.01
        p = pl.greedy_replicate(load, world, extra)
        holds = p.holds()
        Ts = [5, 0, 7, 1][:world] if world > 1 else [9]
        xs = [torch.randn(Ts[rank], H) for _ in range(3)]
        wants = [_dense(x, W13, W2, Wg) for x in xs]
        checks = 0
        log = {}
        for v2 in MODES:
            # two layers sharing one state (exercises pass detection, tables, piggybacked counts)
            ms = [_layer(ctx, p, W13, W2, Wg, v2, layer=l) for l in (0, 1)]
            ctx.record_routes = True
            outs = []
            for step in range(4):
                ctx.step = step
                x, want = xs[step % 3], wants[step % 3]
                for m in ms:
                    out = m(x)
                    torch.testing.assert_close(out.double(), want, rtol=1e-4, atol=1e-4)
                    outs.append(out)
                    checks += 1
                # idle pass: every rank calls with zero tokens
                for m in ms:
                    assert m(torch.empty(0, H)).shape == (0, H)
            ctx.record_routes = False
            st = read_stats(ms)
            for s_ in st:
                if s_["tokens"]:
                    assert holds[s_["topk"].ravel(), s_["dst"].ravel()].all(), "assignment to a rank without a copy"
            assert sum(s_["tokens"] for s_ in st) == 2 * 4 * Ts[rank] + 0
            log[str(v2)] = dict(ctx.v2state.summary()["modes"])
            if v2.get("cost") is OPEN and world > 1 and Ts[rank] >= 0:
                assert ctx.v2state.log["gate_open"] > 0, "adaptive gate never opened with zero overhead"
            if v2.get("cost") is CLOSED:
                assert ctx.v2state.log["gate_open"] == 0
            # determinism: a fresh pair of layers replays the same outputs bit for bit
            ms2 = [_layer(ctx, p, W13, W2, Wg, v2, layer=l) for l in (0, 1)]
            outs2 = []
            for step in range(4):
                ctx.step = step
                for m in ms2:
                    outs2.append(m(xs[step % 3]))
                for m in ms2:
                    m(torch.empty(0, H))
            for a, b in zip(outs, outs2):
                assert torch.equal(a, b), f"nondeterministic output under {v2}"
            read_stats(ms2)
        # padded batch with a validity mask
        m = _layer(ctx, p, W13, W2, Wg, dict(mode="waterfill", info="global"))
        xb = torch.randn(2, 3, H)
        mask = torch.tensor([1, 1, 0, 1, 0, 0], dtype=torch.bool)
        ctx.valid = mask
        out = m(xb).reshape(-1, H)
        ctx.valid = None
        torch.testing.assert_close(out[mask].double(), _dense(xb.reshape(-1, H)[mask], W13, W2, Wg), rtol=1e-4, atol=1e-4)
        assert (out[~mask] == 0).all()
        checks += 1
        # migration under a V2 policy: tables are dropped and rebuilt for the new placement
        m = _layer(ctx, p, W13, W2, Wg, dict(mode="remap", info="prev"))
        x = xs[0]
        for s in range(2):
            ctx.step = s
            m(x)
        new = pl.align_slots(p, pl.greedy_replicate(np.roll(load, 3), world, extra))
        staged, info = m.stage(new)
        assert staged is not None and info["ok"]
        m.commit(staged)
        for s in range(2, 4):
            ctx.step = s
            torch.testing.assert_close(m(x).double(), wants[0], rtol=1e-4, atol=1e-4)
        checks += 1
        # switching back to a V1 policy restores the V1 path
        m.set_policy(policy="primary", info="global", rounds=8, sparse_threshold=0)
        assert m.v2 is None
        torch.testing.assert_close(m(x).double(), wants[0], rtol=1e-4, atol=1e-4)
        checks += 1
        dist.barrier()
        result_q.put((rank, "ok", checks))
    except Exception:  # noqa: BLE001
        result_q.put((rank, "fail", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_local(world=4, port=29661):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, port, q)) for r in range(world)]
    for pr in procs:
        pr.start()
    res = [q.get(timeout=900) for _ in procs]
    for pr in procs:
        pr.join(60)
    return sorted(res)
