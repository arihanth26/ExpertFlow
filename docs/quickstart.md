# Quickstart

ExpertFlow is a research inference engine for Mixture-of-Experts (MoE) language models. It runs Qwen3-MoE and
Mixtral checkpoints with expert parallelism (one process per GPU, each holding a share of the experts) and
continuous batching. It is a v0.1 research release, not production software, and this guide makes no performance
claims. Measured results are in the research reports.

## Which commands were verified

Commands marked **[verified]** ran on a CPU node of the Georgia Tech PACE cluster (Python 3.11, torch 2.16 on CPU,
transformers 5.25.1) through the automated tests `tests/test_public_cli.py`, `tests/test_examples.py`,
`tests/test_api.py` and `tests/test_runtime.py`, from a source checkout with the repository root on `PYTHONPATH`.
Commands marked **[unverified]** have not been run by the test suite yet (package installation, the `expertflow`
console script, GPU runs).

## 1. Install

```bash
git clone <repository url> expertflow && cd expertflow
python -m venv .venv && . .venv/bin/activate
pip install -e .                    # [unverified]
```

Requirements: Python 3.10 or newer, torch, transformers 5.25 or newer, safetensors, huggingface_hub, numpy,
tokenizers. A CUDA GPU is needed only for real models.

## 2. Check the environment

```bash
python -m expertflow doctor         # [verified] torch, CUDA, GPUs, MIG, NCCL, peer access, recommendations
python -m expertflow models         # [verified] supported model matrix
```

Once the package is installed with its console script, `expertflow doctor` and so on are equivalent **[unverified]**.

## 3. Generate on a laptop CPU, no download

The built-in model `expertflow/tiny-random-moe` is a **random, untrained** 8-expert Qwen3-MoE checkpoint with a
byte-level tokenizer, generated locally from a fixed seed. Its output text is meaningless. It exists so that the
whole engine (expert-parallel MoE layers, scheduler, streaming) can run anywhere.

```bash
python -m expertflow generate "Hello" --max-new-tokens 16 --device cpu            # [verified]
python -m expertflow generate "Hello" --stream --max-new-tokens 16 --device cpu   # [verified]
python -m expertflow generate --file prompts.txt --json --device cpu              # [verified]
python examples/cpu_demo.py                                                       # [verified]
```

From Python **[verified]**:

```python
from expertflow import Engine, GenerationConfig

with Engine.from_pretrained("expertflow/tiny-random-moe", device="cpu") as engine:
    r = engine.generate("Hello", GenerationConfig(max_new_tokens=16))
    print(r.text, r.finish_reason, r.usage.completion_tokens)
    for event in engine.stream("Hello", GenerationConfig(max_new_tokens=16)):
        print(event.text, end="", flush=True)
```

The demo model is written to `$EXPERTFLOW_CACHE` (default `~/.cache/expertflow`).

## 4. Several processes (expert parallelism)

One process per device. Rank 0 handles requests; the other ranks serve the collective steps. On CPU the processes
communicate over gloo, which exercises the same distributed code path:

```bash
torchrun --standalone --nproc_per_node=2 examples/distributed_inference.py        # [verified] CPU, gloo
torchrun --standalone --nproc_per_node=2 examples/custom_dispatch.py              # [verified] CPU, gloo
```

On GPUs the same scripts use NCCL **[unverified with the public API]**:

```bash
EXPERTFLOW_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 \
  torchrun --nproc_per_node=4 examples/distributed_inference.py
```

Qwen3-30B-A3B has about 61 GB of bf16 weights in total. `python -m expertflow inspect <model>` prints the estimated
weights per rank for 1, 2, 4 and 8 processes without downloading the weights.

## 5. Dispatch policies

`dispatch="auto"` (the default) always runs the safe default `primary`: every token goes to the primary copy of its
expert. Replica-aware policies (`round_robin`, `hash`, `local`, `greedy`, `waterfill`) are experimental: they must
be requested explicitly and emit an `ExperimentalFeatureWarning`. They change only which copy of an expert runs a
token, never which expert. `examples/custom_dispatch.py` checks that their greedy outputs match `primary`.
Replicas need more than one process and `extra_slots > 0`.

## 6. Serve over HTTP

```bash
python -m expertflow serve --model expertflow/tiny-random-moe --device cpu --port 8000
```

This forwards to the server command line (`python -m expertflow.server`), which binds 127.0.0.1 by default and
refuses other interfaces without an API key. The server over the real engine with the demo model is covered by
`tests/test_server_engine.py` [verified through FastAPI's test client, not over a network socket]. See the server
documentation for its options.

## Next

* [Python API](api.md)
* [Command line](cli.md)
