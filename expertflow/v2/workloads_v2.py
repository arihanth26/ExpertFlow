"""V2 development workloads: domain mixes, drift and labeled synthetic stress, built from the
partitioned real prompts (``prompts.jsonl``). The router is never modified: skew comes only from
which prompts are sampled. Only the calibration and development splits are allowed here; the sealed
test split is refused.

Scenarios
  uniform           equal class mix (text, math, code)
  natural           the V1 mix (0.5 text, 0.3 math, 0.2 code)
  skew-mild         0.6 code, 0.2 text, 0.2 math
  skew-moderate     0.8 code, 0.1 text, 0.1 math
  skew-severe       code only (single domain)
  burst             natural mix, a code burst at 40 percent of the run with 3x arrival rate
  shift             text for the first half, then math/code
  drift             class probabilities move linearly from all text to all code across the run
  rank-split        SYNTHETIC STRESS: rank r serves only class r mod 3 (per-rank routing heterogeneity)
  rank-hot          SYNTHETIC STRESS: rank 0 serves code only, other ranks the natural mix
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..engine import Request
from ..workloads import load_prompts

CLASSES = ("text", "math", "code")
MIXES = {
    "uniform": (1 / 3, 1 / 3, 1 / 3),
    "natural": (0.5, 0.3, 0.2),
    "skew-mild": (0.2, 0.2, 0.6),
    "skew-moderate": (0.1, 0.1, 0.8),
    "skew-severe": (0.0, 0.0, 1.0),
}
SCENARIOS = tuple(MIXES) + ("burst", "shift", "drift", "rank-split", "rank-hot")
SYNTHETIC = ("rank-split", "rank-hot")
ALLOWED_SPLITS = ("calibration", "development")
FRESH_SPLITS = ("v2c-calib", "v2c-eval")  # V2-C held-out pool (data/v2c), only after the freeze


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def class_sequence(scenario, n, world, rng, dwell=32):
    cls = np.array(CLASSES)
    if scenario in MIXES:
        return rng.choice(cls, n, p=np.array(MIXES[scenario]))
    nat = np.array(MIXES["natural"])
    if scenario == "burst":
        seq = rng.choice(cls, n, p=nat)
        a = int(n * 0.4)
        seq[a:a + max(dwell, n // 5)] = "code"
        return seq
    if scenario == "shift":
        return np.where(np.arange(n) < n // 2, "text", rng.choice(["math", "code"], n, p=[0.6, 0.4]))
    if scenario == "drift":
        f = np.arange(n) / max(n - 1, 1)
        p = np.stack([1 - f, np.zeros(n), f], 1)
        return np.array([rng.choice(cls, p=p[i]) for i in range(n)])
    if scenario == "rank-split":
        return np.array([CLASSES[(i % world) % 3] for i in range(n)])
    if scenario == "rank-hot":
        return np.array(["code" if i % world == 0 else rng.choice(cls, p=nat) for i in range(n)])
    raise ValueError(scenario)


def build(scenario, split, seed, n, world, tokenizer, data_dir, rate_per_s=None, out_len=(64, 192), dwell=32,
          max_prompt_tokens=512, min_prompt_tokens=0, chat=True, fresh_ok=False):
    """n requests (request i on rank i mod world); open-loop Poisson arrivals at rate_per_s, or all at t=0.

    fresh_ok: required for the V2-C held-out splits; profile_run sets it only after verifying the freeze."""
    if split in FRESH_SPLITS and not fresh_ok:
        raise ValueError("the V2-C held-out pool requires a verified freeze (frozen_v2.json)")
    if split not in ALLOWED_SPLITS + FRESH_SPLITS:
        raise ValueError(f"V2 workloads use only {ALLOWED_SPLITS} (and {FRESH_SPLITS} after the freeze); '{split}' is not allowed")
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    rng = np.random.default_rng(_seed("v2", scenario, split, seed))
    pools = load_prompts(data_dir, split)
    seq = class_sequence(scenario, n, world, rng, dwell)
    used = {c: rng.permutation(len(pools[c])) for c in pools}
    ptr = {c: 0 for c in pools}
    if not rate_per_s:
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
        for _ in range(len(used[c])):
            rec = pools[c][used[c][ptr[c] % len(used[c])]]
            ptr[c] += 1
            text = tokenizer.apply_chat_template([{"role": "user", "content": rec["prompt"]}], tokenize=False,
                                                 add_generation_prompt=True) if chat else rec["prompt"]
            ids = tokenizer(text, add_special_tokens=False).input_ids[-max_prompt_tokens:]
            if len(ids) >= min_prompt_tokens:
                break
        reqs.append(Request(rid=f"v2-{scenario}-{seed}-{i}:{rec['rid']}", cls=c, arrival=float(arr[i]), prompt_ids=ids,
                            out_len=int(lens[i]), rank=i % world))
    return reqs


def describe(scenario):
    return dict(scenario=scenario, synthetic=scenario in SYNTHETIC,
                mix=dict(zip(CLASSES, MIXES[scenario])) if scenario in MIXES else None)
