"""Deterministic workload scenarios built from partitioned real prompts.

Every scenario is a list of ``Request`` with scheduled arrival times (open loop) and a fixed output
length, so baseline and candidate receive identical work. Classes are switched by request count
(dwell), which keeps scenario meaning independent of hardware speed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .io import read_jsonl

from .engine import Request

SCENARIOS = ("fixed", "stable", "natural", "burst", "shift", "reversal")
MIX = {"text": 0.5, "math": 0.3, "code": 0.2}


def load_prompts(data_dir, split):
    recs = read_jsonl(Path(data_dir, "prompts.jsonl"))
    by = {}
    for r in recs:
        if r["split"] == split:
            by.setdefault(r["cls"], []).append(r)
    return by


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def class_sequence(scenario, n, rng, dwell=32):
    cls = np.array(list(MIX))
    p = np.array(list(MIX.values()))
    if scenario in ("fixed", "stable", "natural"):
        return rng.choice(cls, n, p=p)
    if scenario == "burst":
        seq = rng.choice(cls, n, p=p)
        a = int(n * 0.4)
        seq[a:a + max(dwell, n // 5)] = "code"
        return seq
    if scenario == "shift":
        seq = np.where(np.arange(n) < n // 2, "text", rng.choice(["math", "code"], n, p=[0.6, 0.4]))
        return seq
    if scenario == "reversal":
        blocks = (np.arange(n) // dwell) % 2
        return np.where(blocks == 0, "text", rng.choice(["math", "code"], n, p=[0.6, 0.4]))
    raise ValueError(scenario)


def build(scenario, split, seed, n, world, tokenizer, data_dir, rate_per_s=None, out_len=(64, 192), dwell=32,
          max_prompt_tokens=512, chat=True):
    """n requests; arrivals Poisson at rate_per_s (None or 'fixed' => all at t=0)."""
    rng = np.random.default_rng(_seed(scenario, split, seed))
    pools = load_prompts(data_dir, split)
    seq = class_sequence(scenario, n, rng, dwell)
    used = {c: rng.permutation(len(pools[c])) for c in pools}
    ptr = {c: 0 for c in pools}
    if scenario == "fixed" or not rate_per_s:
        arr = np.zeros(n)
    else:
        rate = np.full(n, float(rate_per_s))
        if scenario == "burst":
            a = int(n * 0.4)
            rate[a:a + max(dwell, n // 5)] *= 3.0
        arr = np.cumsum(rng.exponential(1.0 / rate))
        arr -= arr[0]
    lens = rng.integers(out_len[0], out_len[1] + 1, n)
    reqs = []
    for i in range(n):
        c = str(seq[i])
        rec = pools[c][used[c][ptr[c] % len(used[c])]]
        ptr[c] += 1
        if chat:
            text = tokenizer.apply_chat_template([{"role": "user", "content": rec["prompt"]}], tokenize=False, add_generation_prompt=True)
        else:
            text = rec["prompt"]
        ids = tokenizer(text, add_special_tokens=False).input_ids[-max_prompt_tokens:]
        reqs.append(Request(rid=f"{scenario}-{seed}-{i}:{rec['rid']}", cls=c, arrival=float(arr[i]), prompt_ids=ids,
                            out_len=int(lens[i]), rank=i % world))
    return reqs


def workload_hash(reqs):
    h = hashlib.sha256()
    for r in reqs:
        h.update(f"{r.rid}|{r.arrival:.6f}|{r.out_len}|{r.rank}|{len(r.prompt_ids)}".encode())
        h.update(np.asarray(r.prompt_ids, np.int64).tobytes())
    return h.hexdigest()
