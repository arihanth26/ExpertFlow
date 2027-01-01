"""Opt-in, single-device dispatch microbenchmark. No model download, no job submission."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .dispatch import TorchDispatcher
from .placement import Placement
from .whole_expert import WholeDevice, tuple_table
from .replica_lookup import DeviceLookup, build_lookup, choose_np


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("site/data/replay/stream.json"))
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 8, 32, 128, 512])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA allocation required")
    data = json.loads(args.input.read_text(encoding="utf-8"))
    arm = data["arms"]["baseline"]
    k = data["model"]["top_k"]
    layer = str(data["layers_kept"][0])
    p = Placement(arm["placement_slots"][layer], data["model"]["experts"])
    pool = np.array([r[3] for step in arm["routes"][layer] for r in step])
    rng = np.random.default_rng(345)
    order = random.Random(345)
    for size in args.tokens:
        if size <= 0:
            parser.error("positive token counts required")
        for rank in (0, p.R - 1):
            sample = pool[rng.integers(len(pool), size=size)].ravel()
            ids = torch.as_tensor(sample, device="cuda")
            ti = torch.arange(size, device="cuda").repeat_interleave(k)
            policies = {key: TorchDispatcher(p, "cuda", key) for key in ("primary", "hash", "local")}
            policies["lookup"] = DeviceLookup(p, rank, "cuda")
            policies["whole_uniform"] = WholeDevice(p, "cuda")
            values = policies["whole_uniform"].choose(ids, rank)
            np.testing.assert_array_equal(torch.stack(values, -1).cpu().numpy(), tuple_table(p)[sample])
            for step in range(8):
                dst, slot, idx = policies["lookup"].choose(ids, rank, step, token_index=ti)
                expected = choose_np(build_lookup(p, rank), sample, np.arange(size * k) // k, step)
                np.testing.assert_array_equal(idx.cpu().numpy(), expected)
                np.testing.assert_array_equal(p.slots[dst.cpu().numpy(), slot.cpu().numpy()], sample)
            for obj in policies.values():
                for step in range(30):
                    obj.choose(ids, rank, step, token_index=ti)
            torch.cuda.synchronize()
            times = {name: [] for name in policies}
            names = list(policies)
            for _ in range(20):
                order.shuffle(names)
                for name in names:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for step in range(64):
                        policies[name].choose(ids, rank, step, token_index=ti)
                    end.record()
                    end.synchronize()
                    times[name].append(start.elapsed_time(end) * 1000 / 64)
            print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__, tokens=size,
                                  logical_sender=rank, layer=layer, repeats_us_per_call=times,
                                  median_us={name: float(np.median(t)) for name, t in times.items()})), flush=True)


if __name__ == "__main__":
    main()
