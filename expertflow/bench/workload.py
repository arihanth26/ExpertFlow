"""Benchmark workloads: fixed prompts, synthetic lengths or a JSONL file, with seeded arrival schedules.

Every policy in a comparison receives the identical item list (same prompts, output budgets and arrival offsets); the
workload hash in the run manifest makes this checkable.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

FIXED_PROMPTS = (
    "Explain how a mixture-of-experts layer routes tokens to experts.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Summarize the causes of the French Revolution in three sentences.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "Translate to French: The weather is nice today and we are going to the park.",
    "List five practical tips for writing maintainable code.",
    "Describe the difference between TCP and UDP.",
    "Solve for x: 3x + 7 = 22.",
    "Write a haiku about distributed systems.",
    "Explain what a hash table is to a beginner.",
    "Give a short history of the transistor.",
    "Write a SQL query that returns the ten most recent orders per customer.",
    "Why is the sky blue? Answer in two sentences.",
    "Compare quicksort and mergesort in terms of time and memory.",
    "Draft a polite email declining a meeting invitation.",
    "What are the main components of a GPU?",
)

# small fixed vocabulary for synthetic prompts (approximate token counts: one word ~ one to two tokens)
_VOCAB = ("the of and to in is that for it as with was on be by this are or from at which an have not but all "
          "system model expert token layer data time value number result process method network memory compute "
          "load balance route dispatch replica placement latency throughput request batch queue engine kernel "
          "matrix vector graph signal energy cost").split()


@dataclass
class Item:
    idx: int
    prompt: Optional[str] = None
    messages: Optional[list] = None
    max_tokens: int = 128
    arrival_s: Optional[float] = None     # open-loop offset from run start; None in closed loop


def fixed(n: int, output_len: int) -> list[Item]:
    return [Item(i, prompt=FIXED_PROMPTS[i % len(FIXED_PROMPTS)], max_tokens=output_len) for i in range(n)]


def synthetic(n: int, input_len: int, output_len: int, jitter: float, seed: int) -> list[Item]:
    """Prompts of roughly ``input_len`` words and output budgets of ``output_len``, each scaled by a uniform
    factor in [1 - jitter, 1 + jitter]."""
    rng = random.Random(f"synthetic|{seed}")
    items = []
    for i in range(n):
        li = max(1, round(input_len * rng.uniform(1 - jitter, 1 + jitter)))
        lo = max(1, round(output_len * rng.uniform(1 - jitter, 1 + jitter)))
        words = [rng.choice(_VOCAB) for _ in range(li)]
        items.append(Item(i, prompt=" ".join(words), max_tokens=lo))
    return items


def from_jsonl(path: str, n: Optional[int], output_len: int) -> list[Item]:
    """Lines of {"prompt": str} or {"messages": [...]}, optional "max_tokens". Cycles if n exceeds the file."""
    recs = []
    with open(Path(path), encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not isinstance(r, dict) or ("prompt" in r) == ("messages" in r):
                raise ValueError(f"{path}:{ln}: each line needs exactly one of 'prompt' or 'messages'")
            recs.append(r)
    if not recs:
        raise ValueError(f"{path}: no records")
    n = n or len(recs)
    return [Item(i, prompt=recs[i % len(recs)].get("prompt"), messages=recs[i % len(recs)].get("messages"),
                 max_tokens=int(recs[i % len(recs)].get("max_tokens", output_len))) for i in range(n)]


def shifting(n: int, lens: list[int], output_len: int, seed: int) -> list[Item]:
    """A prompt-length shift trace: the items are split into ``len(lens)`` consecutive phases of (nearly) equal size
    and phase j uses prompts of exactly ``lens[j]`` words. Output budgets are all ``output_len``."""
    if not lens or any(x < 1 for x in lens):
        raise ValueError("shift lengths must be positive integers")
    rng = random.Random(f"shift|{seed}")
    items = []
    for i in range(n):
        li = lens[min(len(lens) - 1, i * len(lens) // n)]
        items.append(Item(i, prompt=" ".join(rng.choice(_VOCAB) for _ in range(li)), max_tokens=output_len))
    return items


def poisson_arrivals(items: list[Item], rate: float, seed: int, burstiness: float = 1.0) -> list[Item]:
    """Open-loop arrivals at a mean of ``rate`` requests/s (inf: all at t=0). First arrival at t=0.

    ``burstiness`` 1.0 gives Poisson arrivals (exponential gaps). Other values draw gaps from a gamma distribution
    with shape ``burstiness`` and the same mean 1/rate, so the coefficient of variation is 1/sqrt(burstiness):
    below 1 arrivals cluster into bursts, above 1 they are more regular. The Poisson case keeps its original random
    stream, so existing workload hashes are unchanged."""
    if not (burstiness > 0 and math.isfinite(burstiness)):
        raise ValueError("burstiness must be a positive finite number")
    rng = random.Random(f"arrivals|{seed}" if burstiness == 1.0 else f"arrivals|{seed}|gamma{burstiness!r}")
    t = 0.0
    for k, it in enumerate(items):
        if rate == float("inf"):
            it.arrival_s = 0.0
            continue
        if k > 0:
            t += rng.expovariate(rate) if burstiness == 1.0 else rng.gammavariate(burstiness, 1.0 / (rate * burstiness))
        it.arrival_s = t
    return items


def workload_hash(items: list[Item]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(asdict(it), sort_keys=True).encode())
    return h.hexdigest()[:16]


def build(kind: str, n: int, input_len: int, output_len: int, jitter: float, seed: int,
          dataset: Optional[str] = None, shift_lens: Optional[list[int]] = None) -> list[Item]:
    if kind == "shift":
        if not shift_lens:
            raise ValueError("--workload shift needs --shift-lens L1,L2,...")
        return shifting(n, list(shift_lens), output_len, seed)
    if kind == "fixed":
        return fixed(n, output_len)
    if kind == "synthetic":
        return synthetic(n, input_len, output_len, jitter, seed)
    if kind == "jsonl":
        if not dataset:
            raise ValueError("--workload jsonl needs --dataset PATH")
        return from_jsonl(dataset, n, output_len)
    raise ValueError(f"unknown workload {kind!r}")
