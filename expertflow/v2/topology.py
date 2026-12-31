"""GPU topology and interconnect probe. JSON output, compact.

  static  (one process, sees all allocated GPUs): nvidia-smi topo -m and -L, MIG detection, device
          properties, CUDA peer-access matrix, measured device-to-device copy bandwidth/latency for
          every visible pair (peer copies when enabled, else staged through the host by the driver).
  nccl    (one process per GPU; torchrun or srun): NCCL all_to_all_single, all_gather_into_tensor,
          all_reduce latency and bandwidth from the exact message sizes the MoE layer uses (count
          exchange, piggybacked counts, gate) up to large token payloads, rank-max timing; NCCL
          transport summary parsed from NCCL_DEBUG=INFO logs (P2P / SHM / NET / NVLS / CollNet).

    python -m expertflow.v2.topology static --out topo_static.json
    srun ... python -m expertflow.v2.topology nccl --out topo_nccl.json
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import re
import subprocess
import time

import torch


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return f"error: {e!r}"


def static(out, sizes_mb=(0.004, 1, 64), reps=10):
    res = dict(kind="static", host=os.uname().nodename, cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
               topo=_sh(["nvidia-smi", "topo", "-m"]), smi_L=_sh(["nvidia-smi", "-L"]),
               smi_q=_sh(["nvidia-smi", "--query-gpu=index,name,pci.bus_id,memory.total,mig.mode.current,power.limit,clocks.max.sm",
                          "--format=csv"]))
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    res["mig"] = vis.startswith("MIG-") or "MIG" in res["smi_L"]
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    res["devices"] = []
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        res["devices"].append(dict(index=i, name=p.name, total_GB=round(p.total_memory / 2**30, 2), sm=p.multi_processor_count,
                                   cc=f"{p.major}.{p.minor}", pci=f"{getattr(p, 'pci_domain_id', 0):04x}:{getattr(p, 'pci_bus_id', 0):02x}:{getattr(p, 'pci_device_id', 0):02x}"))
    res["peer_access"] = [[(i == j) or torch.cuda.can_device_access_peer(i, j) for j in range(n)] for i in range(n)]
    # single-device memory bandwidth (expert weight reads in decode are bandwidth bound)
    res["d2d_local"] = []
    for i in range(n):
        x = torch.empty(int(256 * 2**20), dtype=torch.uint8, device=i)
        y = torch.empty_like(x)
        y.copy_(x)
        torch.cuda.synchronize(i)
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        with torch.cuda.device(i):
            s.record()
            for _ in range(reps):
                y.copy_(x)
            e.record()
        torch.cuda.synchronize(i)
        ms = s.elapsed_time(e) / reps
        res["d2d_local"].append(dict(device=i, MB=256, ms=ms, GBps=2 * 256 / 1024 / (ms / 1e3)))  # read + write
        del x, y
    res["pairs"] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for mb in sizes_mb:
                nb = max(int(mb * 2**20), 16)
                x = torch.empty(nb, dtype=torch.uint8, device=i)
                y = torch.empty(nb, dtype=torch.uint8, device=j)
                y.copy_(x)
                torch.cuda.synchronize(i)
                torch.cuda.synchronize(j)
                t0 = time.perf_counter()
                for _ in range(reps):
                    y.copy_(x, non_blocking=True)
                torch.cuda.synchronize(i)
                torch.cuda.synchronize(j)
                ms = (time.perf_counter() - t0) / reps * 1e3
                res["pairs"].append(dict(src=i, dst=j, MB=mb, ms=ms, GBps=mb / 1024 / (ms / 1e3)))
    _write(out, res)
    return res


def _rank_env():
    r = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    w = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    lr = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    return r, w, lr


def parse_nccl_logs(pattern):
    lines = []
    for f in glob.glob(pattern):
        try:
            with open(f, errors="replace") as fh:
                lines += fh.read().splitlines()
        except OSError:
            pass
    s = dict(lines=len(lines), via={}, examples=[])
    for ln in lines:
        m = re.search(r"via (P2P/[A-Za-z_/]+|SHM/[A-Za-z_/]+|NET/[A-Za-z_/0-9]+|SHM|P2P|NET)", ln)
        if m:
            k = m.group(1)
            s["via"][k] = s["via"].get(k, 0) + 1
            if len(s["examples"]) < 6:
                s["examples"].append(ln.strip()[-160:])
        for key in ("NVLS", "CollNet", "NCCL version", "Using network", "comm 0x"):
            if key in ln and len(s.setdefault("misc", [])) < 12 and key != "comm 0x":
                s["misc"].append(ln.strip()[-160:])
    return s


def nccl(out, E=128, S=18, H=2048, reps=30, nccl_info=True):
    from datetime import timedelta

    import torch.distributed as dist
    rank, world, lr = _rank_env()
    logdir = os.path.join(os.path.dirname(os.path.abspath(out)), "nccl_logs")
    if nccl_info:
        os.makedirs(logdir, exist_ok=True)
        os.environ.setdefault("NCCL_DEBUG", "INFO")
        os.environ.setdefault("NCCL_DEBUG_SUBSYS", "INIT,P2P,SHM,NET,GRAPH")
        os.environ["NCCL_DEBUG_FILE"] = os.path.join(logdir, "nccl.%h.%p.log")
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("MIG-"):
        os.environ.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
    torch.cuda.set_device(lr)
    dev = torch.device("cuda", lr)
    dist.init_process_group("nccl", device_id=dev, timeout=timedelta(minutes=10))
    R = world

    def timed(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        t0 = time.perf_counter()
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        host = (time.perf_counter() - t0) / reps * 1e3
        t = torch.tensor([s.elapsed_time(e) / reps, host], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t[0]), float(t[1])

    res = dict(kind="nccl", world=R, host=os.uname().nodename, cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
               device=torch.cuda.get_device_name(dev), nccl=".".join(map(str, torch.cuda.nccl.version())), ops=[])
    # exact MoE-layer messages: count exchange [R, S] and piggybacked [R, S + E] int64, all_gather [E] int64,
    # gate all_reduce (1 float), then token payloads of T*k rows of H bf16 split evenly
    small = [("a2a_counts", "a2a", R * S, torch.long), ("a2a_counts_piggyback", "a2a", R * (S + E), torch.long),
             ("allgather_counts", "ag", E, torch.long), ("allreduce_flag", "ar", 1, torch.float32)]
    for rows in (16, 128, 1024, 8192, 65536):
        small.append((f"a2a_tokens_{rows}rows", "a2a", rows * H // R * R, torch.bfloat16))
    for name, op, n, dt in small:
        if op == "a2a":
            n = max(n - n % R, R)
            x = torch.ones(n, dtype=dt, device=dev)
            y = torch.empty_like(x)
            fn = lambda x=x, y=y: dist.all_to_all_single(y, x)
        elif op == "ag":
            x = torch.ones(n, dtype=dt, device=dev)
            y = torch.empty(R * n, dtype=dt, device=dev)
            fn = lambda x=x, y=y: dist.all_gather_into_tensor(y, x)
        else:
            x = torch.ones(n, dtype=dt, device=dev)
            fn = lambda x=x: dist.all_reduce(x)
        gpu_ms, host_ms = timed(fn)
        nbytes = x.numel() * x.element_size()
        res["ops"].append(dict(name=name, op=op, bytes_per_rank=nbytes, ms=gpu_ms, host_ms=host_ms,
                               algbw_GBps=nbytes / 2**30 / (gpu_ms / 1e3) if gpu_ms > 0 else None))
    # host sync round trip (the one .cpu() per layer)
    z = torch.zeros(3 * R, dtype=torch.long, device=dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        z.add_(1)
        z.cpu()
    res["host_sync_roundtrip_ms"] = (time.perf_counter() - t0) / reps * 1e3
    dist.barrier()
    if rank == 0:
        if nccl_info:
            time.sleep(1)
            res["transport"] = parse_nccl_logs(os.path.join(logdir, "nccl.*.log"))
        _write(out, res)
    dist.barrier()
    if rank == 0 and nccl_info:  # keep outputs compact
        for f in glob.glob(os.path.join(logdir, "nccl.*.log")):
            with contextlib.suppress(OSError):
                os.remove(f)
    dist.destroy_process_group()
    return res


def _write(out, res):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["static", "nccl"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--E", type=int, default=128)
    ap.add_argument("--S", type=int, default=18)
    ap.add_argument("--H", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--no-nccl-info", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "static":
        static(a.out)
    else:
        nccl(a.out, a.E, a.S, a.H, a.reps, not a.no_nccl_info)


if __name__ == "__main__":
    main()
