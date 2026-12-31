"""Multi-process CPU (gloo) checks of the distributed EP layer. Also used by `ef smoke-local`."""
from __future__ import annotations

import os
import traceback

import numpy as np
import torch
import torch.distributed as dist

from . import placement as pl
from . import reference as ref
from .ep import EPContext, EPMoE, read_stats

E, H, I, K = 8, 16, 8, 2


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    W13 = torch.randn(E, 2 * I, H, generator=g, dtype=torch.float64) / 4
    W2 = torch.randn(E, H, I, generator=g, dtype=torch.float64) / 4
    Wg = torch.randn(E, H, generator=g, dtype=torch.float64)
    return W13, W2, Wg


def _layer(ctx, p, W13, W2, Wg, policy, info):
    s = p.slots[ctx.rank]
    w13 = torch.stack([W13[e] if e >= 0 else torch.zeros_like(W13[0]) for e in s]).float()
    w2 = torch.stack([W2[e] if e >= 0 else torch.zeros_like(W2[0]) for e in s]).float()
    return EPMoE(0, ctx, Wg.float(), p, w13, w2, K, True, policy=policy, info=info)


def _dense(x, W13, W2, Wg):
    idx, w = ref.router_np(x.double().numpy(), Wg.numpy(), K)
    return torch.as_tensor(ref.dense_moe(x.double().numpy(), idx, w, W13.numpy(), W2.numpy()))


def worker(rank, world, port, result_q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        dist.init_process_group("gloo", rank=rank, world_size=world)
        torch.manual_seed(100 + rank)
        ctx = EPContext(rank, world, torch.device("cpu"))
        W13, W2, Wg = _weights()
        extra = world if world > 1 else 0
        rng = np.random.default_rng(0)
        load = rng.gamma(0.5, size=E) + 0.01
        p = pl.greedy_replicate(load, world, extra)
        checks = 0
        Ts = [5, 0, 7, 1][:world] if world > 1 else [9]
        x = torch.randn(Ts[rank], H)
        want = _dense(x, W13, W2, Wg)
        for policy in ("primary", "hash", "round_robin", "local", "waterfill", "greedy"):
            for info in (("global", "local", "stale") if policy == "waterfill" else ("global",)):
                m = _layer(ctx, p, W13, W2, Wg, policy, info)
                for step in range(2):  # second step exercises stale counts
                    ctx.step = step
                    out = m(x)
                    torch.testing.assert_close(out.double(), want, rtol=1e-4, atol=1e-4)
                    checks += 1
                st = read_stats([m])
                assert sum(s["tokens"] for s in st) == 2 * Ts[rank]
        # padded batch with a validity mask
        m = _layer(ctx, p, W13, W2, Wg, "waterfill", "global")
        xb = torch.randn(2, 3, H)
        mask = torch.tensor([1, 1, 0, 1, 0, 0], dtype=torch.bool)
        ctx.valid = mask
        out = m(xb).reshape(-1, H)
        ctx.valid = None
        torch.testing.assert_close(out[mask].double(), _dense(xb.reshape(-1, H)[mask], W13, W2, Wg), rtol=1e-4, atol=1e-4)
        assert (out[~mask] == 0).all()
        checks += 1
        # migration: stage + commit, then outputs unchanged and slots hold the right experts
        new = pl.align_slots(p, pl.greedy_replicate(np.roll(load, 3), world, extra))
        staged, info = m.stage(new)
        assert staged is not None and info["ok"]
        m.commit(staged)
        sums = {e: torch.stack([W13[e].sum(), (W13[e].reshape(-1) * (torch.arange(W13[e].numel(), dtype=torch.float64) % 9973 + 1)).sum()]) for e in range(E)}
        for j, e in enumerate(new.slots[rank]):
            if e >= 0:
                torch.testing.assert_close(m.w13[j].double(), W13[e].float().double())
                torch.testing.assert_close(m.w2[j].double(), W2[e].float().double())
        torch.testing.assert_close(m(x).double(), want, rtol=1e-4, atol=1e-4)
        checks += 1
        # rollback: one rank fails verification, every rank keeps the old map and weights
        before = (m.placement.key(), m.w13.clone())
        if rank == world - 1:
            ctx.fail_next_stage = True
        staged, info = m.stage(pl.align_slots(new, pl.greedy_replicate(np.roll(load, 5), world, extra)))
        assert staged is None and not info["ok"]
        assert m.placement.key() == before[0] and torch.equal(m.w13, before[1])
        torch.testing.assert_close(m(x).double(), want, rtol=1e-4, atol=1e-4)
        checks += 1
        # in-flight decode across a switch: toy recurrence h <- h + moe(h), switch after step 2
        def run(switch):
            mm = _layer(ctx, p, W13, W2, Wg, "waterfill", "global")
            h = x.clone()
            for s in range(5):
                ctx.step = s
                if switch and s == 2:
                    st_, _ = mm.stage(pl.align_slots(p, pl.greedy_replicate(np.roll(load, 1), world, extra)))
                    mm.commit(st_)
                h = h + mm(h)
            return h
        torch.testing.assert_close(run(False), run(True), rtol=1e-5, atol=1e-5)
        checks += 1
        dist.barrier()
        result_q.put((rank, "ok", checks))
    except Exception:
        result_q.put((rank, "fail", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_local(world=4, port=29561):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, port, q)) for r in range(world)]
    for pr in procs:
        pr.start()
    res = [q.get(timeout=600) for _ in procs]
    for pr in procs:
        pr.join(60)
    return sorted(res)


def model_worker(rank, world, port, ckpt, result_q, model_type):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        dist.init_process_group("gloo", rank=rank, world_size=world)
        from transformers import AutoModelForCausalLM
        from . import model as mdl
        ctx = EPContext(rank, world, torch.device("cpu"))
        cfg_model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
        cfg_model.eval()
        config = cfg_model.config
        E_ = mdl.num_experts(config)
        layers = mdl.moe_layer_ids(config)
        extra = world if world > 1 else 0
        rng = np.random.default_rng(1)
        places = {l: pl.greedy_replicate(rng.gamma(0.5, size=E_) + .01, world, extra) for l in layers}
        torch.manual_seed(5)
        ids = torch.randint(0, config.vocab_size, (2, 7))
        with torch.no_grad():
            want = cfg_model(ids).logits
        out = {}
        for pol in ("primary", "waterfill", "round_robin"):
            model, moe, _ = mdl.build(ckpt, ctx, places, dtype=torch.float32, policy=pol)
            with torch.no_grad():
                got = model(ids).logits
            torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-4)
            out[pol] = float((got - want).abs().max())
        result_q.put((rank, "ok", out))
    except Exception:
        result_q.put((rank, "fail", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_model_check(ckpt, world=2, port=29581, model_type="qwen3_moe"):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=model_worker, args=(r, world, port, str(ckpt), q, model_type)) for r in range(world)]
    for pr in procs:
        pr.start()
    res = [q.get(timeout=600) for _ in procs]
    for pr in procs:
        pr.join(60)
    return sorted(res)
