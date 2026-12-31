# Command line

`python -m expertflow <command>` (or `expertflow <command>` once the console script is installed). Every command
has `--help` with examples. The research campaign command line (`python -m expertflow.cli`, also called `ef`) is
unchanged and is also reachable as `expertflow research ...`.

Verified by `tests/test_public_cli.py` on a PACE CPU node with the tiny demo model: `doctor`, `models`, `version`,
`inspect` (model and topology on a machine without GPUs), `generate` (prompt, file, stream, chat, JSON), `profile`,
`research --help`. For `serve` and `benchmark` the tests verify only that arguments are forwarded unchanged and
that a clear error appears when the server or benchmark modules are missing; those tools are separate modules
with their own tests.

| Command | Purpose |
|---|---|
| `doctor [--json]` | Python, torch, transformers, CUDA, GPUs, MIG slices, NCCL, gloo, GPU peer access, launcher variables, recommendations |
| `models [--json]` | Supported model matrix: repo, pinned revision, experts, top-k, layers, parameters, bf16 weight size, what has been verified |
| `generate [PROMPT] [--file F] [--stream] [--chat] [--json]` | Generate text. `--file`: one prompt per line, or JSON lines with a `prompt` field |
| `serve ...` | All arguments go to `python -m expertflow.server` (OpenAI-compatible server; binds 127.0.0.1 by default and refuses other interfaces without an API key) |
| `benchmark ...` | All arguments go to `expertflow.bench.cli.main(argv)` |
| `inspect MODEL [--revision R] [--json]` | Architecture summary from the model config only (no weight download): layers, MoE layers, experts, top-k, bytes per expert, estimated weights per rank for 1, 2, 4 and 8 processes |
| `inspect topology [--json]` | `nvidia-smi topo -m` and the GPU peer access matrix (a notice on machines without GPUs) |
| `profile [--batch N] [--max-new-tokens N] [--torch-profiler] [--json]` | Short generation with per-phase MoE timers on rank 0 (router, info, decide, pack, all-to-all counts, dispatch, expert compute, all-to-all combine, combine) plus forward-pass totals. Profiling adds synchronization; it is not a benchmark |
| `version [--json]` | ExpertFlow, torch, transformers and Python versions |
| `research ...` | Forward to the research command line (`ef`) |

## Engine options (generate, profile)

| Option | Default | Meaning |
|---|---|---|
| `--model` | `expertflow/tiny-random-moe` | Hugging Face repo id, local checkpoint directory, or the random demo model |
| `--revision` | pinned revision for registry models | Model revision |
| `--dispatch` | `auto` | `auto` resolves to `primary`; other policies are experimental and must be explicit |
| `--placement` | `uniform` | `prefix`, `eplb` and `peak` need `--expert-load stats.npy` |
| `--expert-load` | none | `.npy` array [MoE layers, experts] of expert load for load-aware placement |
| `--extra-slots` | 0 | Replica slots per MoE layer across all ranks (needs more than one process) |
| `--dtype` | `auto` | bf16 on GPUs that support it, else fp16; fp32 on CPU |
| `--device` | `auto` | CUDA if available, else CPU |
| `--max-batch-size` | 16 | Concurrent sequences per rank |
| `--max-seq-len` | 4096 | Prompt plus completion limit (also capped by the model's position limit) |

## Generation options

`--max-new-tokens` (64), `--temperature` (0 means greedy), `--top-p` (1.0), `--top-k` (0 means off), `--seed`,
`--stop TEXT` (repeatable).

## Several processes

```bash
torchrun --nproc_per_node=4 -m expertflow generate --model Qwen/Qwen3-30B-A3B-Instruct-2507 "Hello"
```

Rank 0 prints the output; the other ranks serve collective steps and exit when rank 0 is done. Not yet run on GPUs
with the public command line.

## Exit codes

0 success; 1 `doctor` could not import torch, or `inspect` found an unsupported architecture; 2 ExpertFlow error
(invalid configuration, unsupported model or hardware, missing server or benchmark module); 130 interrupted.
`serve` and `benchmark` return the exit code of the forwarded tool.
