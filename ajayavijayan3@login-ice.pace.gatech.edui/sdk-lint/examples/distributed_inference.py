"""Distributed expert-parallel inference: one process per GPU, launched with torchrun.

Prerequisites: ExpertFlow installed; for GPUs, NVIDIA drivers with NCCL. Each process holds every non-expert weight
and 1/N of the experts. Rank 0 owns the requests; the other ranks serve the collective steps until rank 0 closes.

Resources:
  * CPU (no GPU, gloo backend), random demo model, nothing downloaded:
        torchrun --nproc_per_node=2 examples/distributed_inference.py
  * GPUs, Qwen3-30B-A3B (about 61 GB bf16 weights in total, 2 or more GPUs with 48 GB or more each):
        EXPERTFLOW_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 torchrun --nproc_per_node=4 examples/distributed_inference.py
"""
import os

from expertflow import Engine, GenerationConfig

MODEL = os.environ.get("EXPERTFLOW_MODEL", "expertflow/tiny-random-moe")


def main():
    engine = Engine.from_pretrained(MODEL, max_batch_size=8)
    if engine.is_main_process:
        prompts = [f"Prompt {i}: explain load balancing" for i in range(8)]
        responses = engine.generate(prompts, GenerationConfig(max_new_tokens=16))
        for r in responses:
            print(f"{r.request_id}: {r.usage.completion_tokens} tokens, {r.finish_reason}")
        s = engine.stats()
        print(f"world_size={s.world_size} dispatch={s.dispatch} completed={s.requests_completed} "
              f"moe_imbalance_mean={s.moe_imbalance_mean}")
    engine.close()  # rank 0: stops all ranks; other ranks: returns once rank 0 has closed


if __name__ == "__main__":
    main()
