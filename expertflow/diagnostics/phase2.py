"""Phase 2: expert-parallel runs compared with the Phase 1 stock references.

One process per GPU (or MIG slice) via srun/torchrun, or gloo on CPU (tests). The EP model is built
with ``expertflow.model.build`` and the V1 placement (uniform, ``--extra`` replica slots). Rank 0
drives every forward; the other ranks issue matched empty MoE calls (the V1 equivalence pattern).

Per variant: free running (per-layer captures and final logits) against T32 and S16, teacher-forced
layer and teacher-forced MoE against T32, and optionally greedy generation against T32. Results:
<out>/phase2.json (rewritten after each variant) and, when Phase 1 results exist, <out>/verdict.json.

usage: python -m expertflow.diagnostics.phase2 --model-path M --ref P1_OUT --out OUT [--extra 16]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from . import equivalence as eq

# name -> spec. dtype, dispatch policy, strict bf16 reductions, batch-of-1 free running, teacher forcing, generation
VARIANTS = {
    "ep-fp32-primary": dict(dtype="float32", policy="primary", strict=False, batch1=False, tf=True, gen=True),
    "ep-fp32-round_robin": dict(dtype="float32", policy="round_robin", strict=False, batch1=False, tf=True, gen=False),
    "ep-bf16-primary": dict(dtype="bfloat16", policy="primary", strict=False, batch1=False, tf=True, gen=True),
    "ep-bf16strict-primary": dict(dtype="bfloat16", policy="primary", strict=True, batch1=False, tf=True, gen=False),
    "ep-bf16-primary-batch1": dict(dtype="bfloat16", policy="primary", strict=False, batch1=True, tf=False, gen=False),
    "ep-bf16-round_robin": dict(dtype="bfloat16", policy="round_robin", strict=False, batch1=False, tf=True, gen=False),
}
DEFAULT = list(VARIANTS)
EST_S = dict(build_float32=600, build_bfloat16=360, variant=420)  # conservative per-step priors for the deadline check


def init_dist(timeout_min=30):
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    to = timedelta(minutes=timeout_min)
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("MIG-"):
            os.environ.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
        dist.init_process_group("nccl", device_id=device, timeout=to, rank=rank, world_size=world)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo", timeout=to, rank=rank, world_size=world)
    return rank, world, device


def _agree(flag, device):
    t = torch.tensor([float(flag)], device=device)
    if dist.get_world_size() > 1:
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def run(model_path, ref_dir, out_dir, variants=DEFAULT, extra=16, deadline=None, gen_new=None, log=print):
    from transformers import AutoConfig
    from .. import model as mdl
    from .. import placement as pl
    from ..ep import EPContext
    rank, world, device = init_dist()
    ctx = EPContext(rank, world, device)
    driver = rank == 0
    ref_dir, out_dir = Path(ref_dir), Path(out_dir)
    inp = torch.load(ref_dir / "inputs.pt", weights_only=True)
    ids, mask, prompts = inp["ids"], inp["mask"], inp["prompts"]
    subset = list(inp.get("subset", range(ids.shape[0])))
    rows = eq.subset_rows(mask, subset)
    ids_s, mask_s = ids[subset], mask[subset]
    sha = eq.inputs_sha(ids, mask, prompts)
    seq = eq.seq_index(mask)
    T = S16 = T_gen = None
    res = dict(inputs=dict(sha=sha, sha_phase1=inp.get("sha"), n_valid=int(mask.sum()), batch=list(ids.shape), subset=subset,
                           n_subset=int(rows.sum())),
               world=world, extra=extra, env={}, variants={}, skipped=[], started=time.time())
    if driver:
        out_dir.mkdir(parents=True, exist_ok=True)
        T = eq.load_reference(ref_dir / "ref" / "T32")
        norm_w, lm_w, eps = eq.head_weights(model_path)
        T["logits"] = eq.head_logits(T["h_final_all"], norm_w, lm_w, eps, torch.float32)
        res["logits_reconstruction_T32"] = eq.reconstruction_check(T["logits"], T["logits_summary"])
        sd = ref_dir / "ref" / "S16"
        if (sd / "h_final_all.pt").exists():  # S16 logits rebuilt in bf16 on this node's CPU (descriptive V1 replication)
            S16 = eq.head_logits(torch.load(sd / "h_final_all.pt", weights_only=True), norm_w, lm_w, eps, torch.bfloat16)
            res["logits_reconstruction_S16"] = eq.reconstruction_check(S16, torch.load(sd / "logits_summary.pt", weights_only=True))
        del lm_w
        if (ref_dir / "ref" / "T32" / "gen.json").exists():
            T_gen = json.loads((ref_dir / "ref" / "T32" / "gen.json").read_text())
    p1_path = ref_dir / "phase1.json"
    p1 = json.loads(p1_path.read_text()) if driver and p1_path.exists() else None
    t32_inv = (p1 or {}).get("env", {}).get("T32", {}).get("rotary_inv_freq")
    have_gen = _agree(T_gen is not None, device)
    n_new = gen_new if gen_new is not None else (len(T_gen[0]["tokens"]) if T_gen else 0)
    n_new = int(_bcast_int(n_new, device))

    def save():
        if driver:
            res["elapsed_s"] = time.time() - res["started"]
            eq.write_json(out_dir / "phase2.json", res)

    def short(need):
        return _agree(deadline is not None and time.time() + need > deadline, device)

    config = AutoConfig.from_pretrained(model_path)
    E = mdl.num_experts(config)
    places = {l: pl.uniform(E, world, extra) for l in mdl.moe_layer_ids(config)}
    order = [v for v in variants if v in VARIANTS]
    groups = []
    for v in order:
        dt = VARIANTS[v]["dtype"]
        if dt not in groups:
            groups.append(dt)
    for dt in groups:
        names = [v for v in order if VARIANTS[v]["dtype"] == dt]
        if short(EST_S[f"build_{dt}"] + EST_S["variant"]):
            res["skipped"] += names
            save()
            continue
        t0 = time.time()
        eq.set_precision(False)
        model, moe, _ = mdl.build(model_path, ctx, places, dtype=getattr(torch, dt), policy="primary")
        if device.type == "cuda":
            torch.cuda.synchronize()
        dist.barrier()
        peer = eq.Peer(ctx, moe)
        cap = eq.Capture(model, moe) if driver else None
        if driver:
            env = eq.env_info(model)
            if t32_inv and env.get("rotary_inv_freq"):
                env["rotary_inv_freq_maxdiff_vs_T32"] = max(abs(a - b) for a, b in zip(env["rotary_inv_freq"], t32_inv))
            env["build_s"] = time.time() - t0
            env["resident"] = mdl.resident_bytes(model, moe)
            res["env"][dt] = env
        log(f"built {dt} in {time.time() - t0:.1f}s")
        for name in names:
            spec = VARIANTS[name]
            if short(EST_S["variant"]):
                res["skipped"].append(name)
                save()
                continue
            t1 = time.time()
            flags = eq.set_precision(spec["strict"])
            for m in moe.values():
                m.set_policy(policy=spec["policy"], info="global", rounds=8, sparse_threshold=0)
            v = dict(spec=spec, precision=flags, device=str(device))
            if driver:
                cap.reset()
            if spec["batch1"]:
                if driver:
                    cap.enabled = False
                lg = eq.run_full(model, ids, mask, peer, cap=None, batch1=True)
                if driver:
                    cap.enabled = True
            else:
                lg = eq.run_full(model, ids, mask, peer, cap=cap)
            if driver:
                if not spec["batch1"]:
                    v["fr"] = eq.compare_records(T, eq.slice_records(cap.records(), rows), "fr")
                v["logits_vs_T32"] = eq.logits_metrics(T["logits"], lg, seq)
                if S16 is not None:
                    v["logits_vs_S16"] = eq.logits_metrics(S16, lg, seq)
                v["fr_s"] = time.time() - t1
            if spec["tf"] and not spec["batch1"]:
                if driver:
                    cap.reset()
                eq.run_full(model, ids_s, mask_s, peer, cap=cap)  # the model's own mask and rotary tables for the subset batch
                kwargs = cap.layer_kwargs if driver else None
                if driver:
                    cap.reset()
                eq.run_tfl(model, T["h_in"] if driver else None, mask_s, kwargs, peer, cap)
                if driver:
                    v["tfl"] = eq.compare_records(T, cap.records(), "tfl")
                    cap.reset()
                eq.run_tfm(model, T["moe_in"] if driver else None, peer, cap)
                if driver:
                    v["tfm"] = eq.compare_records(T, cap.records(), "tfm")
            if spec["gen"] and have_gen and n_new > 0:
                if driver:
                    cap.enabled = False
                g = eq.greedy(model, prompts, n_new, peer)
                if driver:
                    cap.enabled = True
                    v["gen"] = eq.gen_compare(T_gen, g)
                    v["gen_tokens"] = [x["tokens"] for x in g]
            v["elapsed_s"] = time.time() - t1
            if driver:
                res["variants"][name] = v
                lv = v["logits_vs_T32"]
                log(f"{name}: vs T32 kl={lv['kl_mean']:.3g} flips_nontie={lv['flips_nontie']} top1={lv['top1_agree']:.4f} "
                    f"({v['elapsed_s']:.1f}s)")
            save()
            dist.barrier()
        if cap is not None:
            cap.close()
        del model, moe, peer, cap
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        dist.barrier()
    res["finished"] = time.time()
    save()
    if driver and p1 is not None:
        from .verdict import evaluate
        eq.write_json(out_dir / "verdict.json", evaluate(p1, json.loads((out_dir / "phase2.json").read_text())))
    dist.barrier()
    dist.destroy_process_group()
    return res if driver else None


def _bcast_int(x, device):
    t = torch.tensor([int(x)], device=device, dtype=torch.long)
    if dist.get_world_size() > 1:
        dist.broadcast(t, 0)
    return int(t.item())


def _local_worker(rank, world, port, args, q):
    import traceback
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    try:
        run(*args["pos"], **args["kw"])
        q.put((rank, "ok", ""))
    except Exception:
        q.put((rank, "fail", traceback.format_exc()))


def run_local(model_path, ref_dir, out_dir, world=2, port=29631, **kw):
    """Spawn ``world`` CPU (gloo) processes running ``run`` (tests and local smoke checks)."""
    import torch.multiprocessing as mp
    c = mp.get_context("spawn")
    q = c.Queue()
    kw.setdefault("log", _quiet)
    args = dict(pos=(str(model_path), str(ref_dir), str(out_dir)), kw=kw)
    procs = [c.Process(target=_local_worker, args=(r, world, port, args, q)) for r in range(world)]
    for p in procs:
        p.start()
    res = [q.get(timeout=900) for _ in procs]
    for p in procs:
        p.join(60)
    return sorted(res)


def _quiet(*a):
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ref", required=True, help="Phase 1 output directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default=",".join(DEFAULT))
    ap.add_argument("--extra", type=int, default=16)
    ap.add_argument("--gen-new", type=int, default=None)
    ap.add_argument("--deadline", type=float, default=None)
    a = ap.parse_args(argv)
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    log = (lambda *m: print(time.strftime("%H:%M:%S"), *m, flush=True)) if rank == 0 else (lambda *m: None)
    run(a.model_path, a.ref, a.out, variants=a.variants.split(","), extra=a.extra, deadline=a.deadline, gen_new=a.gen_new, log=log)


if __name__ == "__main__":
    main()
