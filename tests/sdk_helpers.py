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
