"""Measure NCCL all_to_all_single and send/recv bandwidth across visible GPUs and test SIGUSR1 delivery.

Launch with torchrun. Rank 0 writes JSON to --out.
"""
import argparse, json, os, signal, time
import torch
import torch.distributed as dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--wait-signal", type=float, default=0.0)
    a = ap.parse_args()
    got = {"n": 0}
    signal.signal(signal.SIGUSR1, lambda *_: got.__setitem__("n", got["n"] + 1))
    dist.init_process_group("nccl")
    r, R = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    res = {"world": R, "a2a": [], "p2p": []}
    for mb in [0.0625, 0.25, 1, 4, 16, 64, 256]:
        n = int(mb * 2**20 / 2)
        n -= n % R
        x = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        y = torch.empty_like(x)
        for _ in range(3):
            dist.all_to_all_single(y, x)
        torch.cuda.synchronize()
        dist.barrier()
        reps = 20
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            dist.all_to_all_single(y, x)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / reps
        t = torch.tensor([ms], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        res["a2a"].append(dict(MB_per_rank=mb, ms_rank_max=t.item(), algbw_GBps=mb / 1024 / (t.item() / 1e3)))
    if R >= 2:
        for mb in [1, 16, 64, 256]:
            n = int(mb * 2**20 / 2)
            x = torch.randn(n, device="cuda", dtype=torch.bfloat16)
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter()
            for _ in range(10):
                if r == 0:
                    dist.send(x, 1)
                elif r == 1:
                    dist.recv(x, 0)
            torch.cuda.synchronize(); dist.barrier()
            ms = (time.perf_counter() - t0) / 10 * 1e3
            res["p2p"].append(dict(MB=mb, ms=ms, GBps=mb / 1024 / (ms / 1e3)))
    if a.wait_signal > 0:
        t0 = time.time()
        while time.time() - t0 < a.wait_signal and got["n"] == 0:
            time.sleep(0.2)
    flag = torch.tensor([got["n"]], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    res["usr1_all_ranks"] = int(flag.item())
    if r == 0:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, f"nccl_{R}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
