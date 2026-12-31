"""Basic generation with the ExpertFlow Python API.

Prerequisites: ExpertFlow installed from source (`pip install -e .` in a checkout).
Resources: with the default model (expertflow/tiny-random-moe, a random untrained demo model generated locally)
this runs on a laptop CPU in seconds and downloads nothing; its output text is meaningless.
To use a real model, set EXPERTFLOW_MODEL, for example Qwen/Qwen3-30B-A3B-Instruct-2507, which needs about
61 GB of GPU memory for its bf16 weights (one large GPU, or several GPUs with torchrun; see distributed_inference.py).

Run:  python examples/basic_generation.py
"""
import os

from expertflow import Engine, GenerationConfig

MODEL = os.environ.get("EXPERTFLOW_MODEL", "expertflow/tiny-random-moe")


def main():
    with Engine.from_pretrained(MODEL) as engine:
        response = engine.generate("Mixture-of-experts models", GenerationConfig(max_new_tokens=32))
        print(repr(response.text))
        print(f"finish_reason={response.finish_reason} prompt_tokens={response.usage.prompt_tokens} "
              f"completion_tokens={response.usage.completion_tokens} latency={response.latency_s:.3f}s")
        reply = engine.chat([{"role": "user", "content": "What is expert parallelism?"}], GenerationConfig(max_new_tokens=32))
        print(repr(reply.text))


if __name__ == "__main__":
    main()
