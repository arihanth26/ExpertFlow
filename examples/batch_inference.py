"""Batch inference: many prompts submitted at once and served with continuous batching.

Prerequisites: ExpertFlow installed. Resources: default model (expertflow/tiny-random-moe, random and untrained,
no download) runs on CPU in seconds. Real models need GPUs; set EXPERTFLOW_MODEL.

Requests join the running batch between decode steps and leave as soon as they finish, so short and long
requests can share the engine. max_batch_size bounds concurrent sequences per rank.

Run:  python examples/batch_inference.py
"""
import os
import time

from expertflow import Engine, GenerationConfig

MODEL = os.environ.get("EXPERTFLOW_MODEL", "expertflow/tiny-random-moe")

PROMPTS = [f"Request {i}: summarize the history of computing" for i in range(12)]


def main():
    with Engine.from_pretrained(MODEL, max_batch_size=4) as engine:
        # different lengths per request: shorter requests free their slot early for waiting ones
        configs = [GenerationConfig(max_new_tokens=8 + 4 * (i % 4)) for i in range(len(PROMPTS))]
        t = time.perf_counter()
        responses = engine.generate(PROMPTS, configs)
        wall = time.perf_counter() - t
        for p, r in zip(PROMPTS, responses):
            print(f"{p[:12]:12s} -> {r.usage.completion_tokens:3d} tokens, finish={r.finish_reason}, ttft={r.ttft_s:.3f}s")
        s = engine.stats()
        print(f"{s.requests_completed} requests, {s.completion_tokens} completion tokens in {wall:.2f}s "
              f"(mean TTFT {s.mean_ttft_s:.3f}s)")


if __name__ == "__main__":
    main()
