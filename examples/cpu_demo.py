"""CPU demo: the full ExpertFlow path (expert-parallel MoE layers, continuous batching, streaming, stats) on a
laptop, with no GPU and no download.

Prerequisites: ExpertFlow installed (torch CPU build is fine). Resources: under 1 GB of RAM, a few seconds.
The model, expertflow/tiny-random-moe, is a RANDOM, UNTRAINED 8-expert Qwen3-MoE checkpoint generated locally:
its output text is meaningless. It exists to demonstrate and test the engine.

Run:  python examples/cpu_demo.py
"""
from expertflow import Engine, GenerationConfig


def main():
    with Engine.from_pretrained("expertflow/tiny-random-moe", device="cpu", max_batch_size=4) as engine:
        info = engine.model_info()
        print(f"model: {info['model']} ({info['experts']} experts, top-{info['top_k']}, {info['layers']} layers, "
              f"dispatch={info['dispatch']}, device={info['device']})")
        r = engine.generate("Hello, ExpertFlow", GenerationConfig(max_new_tokens=16))
        print("greedy:", repr(r.text), r.finish_reason)
        streamed = "".join(e.text for e in engine.stream("Hello, ExpertFlow", GenerationConfig(max_new_tokens=16)))
        print("streamed text equals generate:", streamed == r.text)
        batch = engine.generate([f"prompt {i}" for i in range(6)], GenerationConfig(max_new_tokens=8))
        print("batch:", [x.usage.completion_tokens for x in batch])
        s = engine.stats()
        print(f"stats: {s.requests_completed} requests, {s.completion_tokens} tokens, mean TTFT {s.mean_ttft_s:.4f}s")


if __name__ == "__main__":
    main()
