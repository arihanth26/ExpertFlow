"""Sharded campaigns: split a plan into many short, parallel Slurm jobs that respect the QOS cap.

PACE ICE QOS coc-ice caps every job at 960 GPU-minutes (MaxTRESMinsPerJob gres/gpu=960): 8 GPUs for
2 hours or 4 GPUs for 4 hours. A campaign is a list of waves. Each wave's blocks are packed into shard
jobs that run in parallel; a wave starts after the waves it depends on. All shards of one model share
one run directory (one block result file per block, written atomically), and the first shard to start
pins every pending sibling to its GPU type, so one model's comparisons never mix hardware.
"""
from __future__ import annotations

import json
import math

from . import plans as P

GPU_MIN_CAP = 960        # QOS coc-ice MaxTRESMinsPerJob gres/gpu
OVERHEAD_S = 900         # release copy, verified weight staging and model load, before the first block
SLACK = 1.15             # headroom on the block runtime priors
CAMPAIGN_FILE = "campaign.json"


def need_seconds(blocks, plan):
    """Walltime so the runner's per-block guard (est*factor + margin remaining) admits every block."""
    f, m = plan.get("est_factor", 1.5), plan.get("margin_s", 900)
    t, worst = 0.0, 0.0
    for b in blocks:
        e = b.get("est_s", 600)
        worst = max(worst, t + e * f + m)
        t += e
    return (OVERHEAD_S + worst) * SLACK


def pack(blocks, plan, cap_s, prefix=()):
    """First-fit decreasing on estimated time; plan order is kept inside each shard."""
    order = {b["id"]: i for i, b in enumerate(blocks)}
    bins: list[list] = []
    for b in sorted(blocks, key=lambda b: -b.get("est_s", 600)):
        for s in bins:
            cand = sorted(s + [b], key=lambda x: order[x["id"]])
            if need_seconds(list(prefix) + cand, plan) <= cap_s:
                s[:] = cand
                break
        else:
            if need_seconds(list(prefix) + [b], plan) > cap_s:
                raise ValueError(f"block {b['id']} cannot fit one job of {cap_s} s")
            bins.append([b])
    bins.sort(key=lambda s: order[s[0]["id"]])
    return [list(prefix) + s for s in bins]


def waves_qwen(plan):
    B = {b["id"]: b for b in plan["blocks"]}
    ids = list(B)
    sel = lambda pred: [B[i] for i in ids if pred(i)]
    w = [
        dict(name="eq", blocks=sel(lambda i: i == "w1-equivalence"), prefix=[], after=[]),
        dict(name="cal", blocks=sel(lambda i: i in ("w2-calibrate", "w2-calib-load")), prefix=[], after=[]),
        dict(name="d1", blocks=sel(lambda i: i == "w2-demo" or i.startswith(("w3-D-", "w3-Z-", "w3-R-"))), prefix=[],
             after=[("cal", "afterok")]),
        dict(name="d2", blocks=sel(lambda i: i.startswith(("w3-M-", "w3-A-", "w3-J-")) or i == "w3-quality-dev"),
             prefix=[B["w3-selectD"]], after=[("d1", "afterany")]),
        dict(name="f", blocks=sel(lambda i: i.startswith("w5-")), prefix=[B["w4-freeze"]],
             after=[("d2", "afterany"), ("eq", "afterany")]),
    ]
    _check_cover(plan, w)
    return w


def waves_mixtral(plan):
    B = {b["id"]: b for b in plan["blocks"]}
    ids = list(B)
    sel = lambda pred: [B[i] for i in ids if pred(i)]
    w = [
        dict(name="eq", blocks=sel(lambda i: i == "x1-equivalence"), prefix=[], after=[]),
        dict(name="cal", blocks=sel(lambda i: i in ("x2-calibrate", "x2-calib-load")), prefix=[], after=[]),
        dict(name="s", blocks=sel(lambda i: i.startswith("x3-")), prefix=[], after=[("cal", "afterok")]),
    ]
    _check_cover(plan, w)
    return w


def _check_cover(plan, waves):
    got = [b["id"] for w in waves for b in w["prefix"] + w["blocks"]]
    want = [b["id"] for b in plan["blocks"]]
    missing = set(want) - set(got)
    assert not missing, f"blocks not assigned to a wave: {sorted(missing)}"


def hms(s):
    s = int(math.ceil(s / 600.0) * 600)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:00"


def build(model, plan, ngpu, cpus_per_gpu=6, mem_per_gpu_g=56, target_s=None):
    """Return the shard list (name, wave, blocks, time, deps by wave) for one model campaign."""
    cap_s = GPU_MIN_CAP * 60 // ngpu
    target_s = min(target_s or cap_s, cap_s)
    waves = waves_qwen(plan) if model == "qwen" else waves_mixtral(plan)
    tag = "q" if model == "qwen" else "x"
    shards = []
    for w in waves:
        for k, blocks in enumerate(pack(w["blocks"], plan, target_s, w["prefix"]), 1):
            t = min(cap_s, need_seconds(blocks, plan))
            shards.append(dict(name=f"ef-{tag}-{w['name']}-{k:02d}", wave=w["name"], after=w["after"],
                               blocks=blocks, time=hms(t), gres=f"gpu:{ngpu}", cpus=ngpu * cpus_per_gpu,
                               mem=f"{ngpu * mem_per_gpu_g}G"))
    return shards


def describe(shards):
    lines = []
    for s in shards:
        est = sum(b.get("est_s", 0) for b in s["blocks"])
        lines.append(f"{s['name']:14s} wave={s['wave']:4s} {s['gres']} t={s['time']} blocks={len(s['blocks']):2d} "
                     f"est={est/3600:.2f}h after={s['after']} [{', '.join(b['id'] for b in s['blocks'])}]")
    return "\n".join(lines)
