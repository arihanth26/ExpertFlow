"""Shared helpers for the SDK tests (public API, runtime, CLI, examples). CPU only, tiny demo model."""
from __future__ import annotations

import os
import socket
from pathlib import Path

DEMO = "expertflow/tiny-random-moe"

PROMPTS = [
    "Hello",
    "The quick brown fox jumps over the lazy dog",
    "a",
    "Mixture-of-experts models route each token to a few experts.",
    "1 2 3 4 5 6 7 8 9 10 11 12",
]


def use_cache(path) -> Path:
    """Point the ExpertFlow cache (demo model location) at a test directory."""
    os.environ["EXPERTFLOW_CACHE"] = str(path)
    return Path(path)


def demo_path():
    from expertflow.demo_model import ensure_demo_model
    return ensure_demo_model()


def hf_reference(path, prompt_ids, max_new, eos_ids=(256,)):
    """Greedy continuation with the stock transformers model (no ExpertFlow code), full recompute per token."""
    import torch
    from transformers import AutoModelForCausalLM
    key = str(path)
    cache = hf_reference.__dict__.setdefault("models", {})
    if key not in cache:
        m = AutoModelForCausalLM.from_pretrained(key, dtype=torch.float32)
        m.eval()
        cache[key] = m
    m = cache[key]
    ids = list(prompt_ids)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            logits = m(input_ids=torch.tensor([ids])).logits[0, -1]
            t = int(torch.argmax(logits.float()))
            out.append(t)
            ids.append(t)
            if t in eos_ids:
                break
    return out


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def dist_worker(rank, world, port, cache, prompts, lens, kw, q):
    """One rank of a CPU (gloo) Engine run. Rank 0 generates; every rank closes the engine."""
    import traceback
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                      LOCAL_RANK=str(rank), EXPERTFLOW_CACHE=str(cache), OMP_NUM_THREADS="1")
    try:
        import warnings
        from expertflow import Engine, ExpertFlowError, GenerationConfig
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = Engine.from_pretrained(DEMO, device="cpu", **kw)
        out = None
        if e.is_main_process:
            res = e.generate(prompts, [GenerationConfig(max_new_tokens=n) for n in lens])
            evs = list(e.stream(prompts[0], GenerationConfig(max_new_tokens=lens[0])))
            st = e.stats()
            out = dict(tokens=[r.token_ids for r in res], stream=[x.token_id for x in evs], world=st.world_size,
                       imbalance=st.moe_imbalance_mean, dispatch=st.dispatch, completed=st.requests_completed,
                       remote_fraction=st.remote_fraction, dispatch_bytes=st.dispatch_bytes,
                       combine_bytes=st.combine_bytes)
            # switch policy on every rank, outputs must not change
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                e.set_dispatch("round_robin" if st.dispatch == "primary" else "primary")
            out["switched"] = [r.token_ids for r in e.generate(prompts, [GenerationConfig(max_new_tokens=n) for n in lens])]
            e.reset_stats()
            out["after_reset"] = e.stats().requests_completed
        else:
            try:
                e.generate("x")
                out = "worker accepted a request"
            except ExpertFlowError:
                out = "worker refused"
        e.close()
        q.put((rank, "ok", out))
    except Exception:
        q.put((rank, "fail", traceback.format_exc()))


def run_dist(world, cache, prompts, lens, kw, timeout=600):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target=dist_worker, args=(r, world, port, str(cache), prompts, lens, kw, q)) for r in range(world)]
    for p in procs:
        p.start()
    res = [q.get(timeout=timeout) for _ in procs]
    for p in procs:
        p.join(60)
    return sorted(res, key=lambda r: r[0])
