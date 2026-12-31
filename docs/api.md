# Python API

```python
from expertflow import Engine, GenerationConfig
```

`import expertflow` does not import torch; `Engine` is loaded on first use. Everything shown here is covered by
`tests/test_api.py` and `tests/test_runtime.py` on CPU with the tiny random demo model (world size 1, and world
size 2 over gloo). GPU behavior of the public API has not been verified yet; see "Status" below.

## Creating an engine

```python
engine = Engine.from_pretrained(
    "Qwen/Qwen3-30B-A3B-Instruct-2507",  # repo id, local checkpoint dir, or "expertflow/tiny-random-moe"
    revision=None,          # default: the revision pinned in expertflow.models_registry, if the model is listed
    expert_parallel=True,
    dispatch="auto",        # "auto" always resolves to the safe default "primary"
    placement="uniform",    # "prefix", "eplb", "peak" need expert_load=...
    extra_slots=0,          # replica slots per MoE layer across all ranks (needs more than one process)
    dtype="auto",           # bf16 on GPUs that support it, else fp16; fp32 on CPU
    device="auto",          # CUDA if available, else CPU
    max_batch_size=16,      # concurrent sequences per rank
    max_seq_len=4096,       # prompt plus completion (also capped by the model's position limit)
)
engine = Engine(EngineConfig(model="expertflow/tiny-random-moe", device="cpu"))   # equivalent forms
engine = Engine.from_config(config)
```

Other keyword arguments of `from_pretrained`: `world_size` (checked against the launcher), `backend` (`nccl` or
`gloo`), `dispatch_info` (`global`, `local`, `stale`), `dispatch_rounds`, `trust_remote_code`, `expert_load`
(array [MoE layers, experts], [MoE layers, steps, experts] for `peak`, or a `.npy` path).

Supported architectures: `qwen3_moe` and `mixtral`. Anything else raises `UnsupportedModelError`.
`expertflow/tiny-random-moe` is a random, untrained model generated locally (no download); its text is meaningless.

## Requests

| Method | Returns | Notes |
|---|---|---|
| `generate(prompt, config=None, request_id=None)` | `Response` | |
| `generate([p1, p2, ...], config_or_list=None, request_id=None)` | `list[Response]` | One config for all prompts or one per prompt. `request_id`: a list of ids or a prefix (ids become `<prefix>-<i>`) |
| `generate_ids([[ids...], ...], config=None)` | `list[Response]` | Pre-tokenized prompts; no special tokens added |
| `stream(prompt, config=None, request_id=None)` | iterator of `TokenEvent` | Closing the iterator early cancels the request |
| `chat(messages, config=None, request_id=None)` | `Response` | Uses the tokenizer's chat template |
| `stream_chat(messages, config=None, request_id=None)` | iterator of `TokenEvent` | |
| `cancel(request_id)` | `bool` | False if unknown or already finished |
| `count_tokens(text)` | `int` | Prompt tokens the engine would use for `text` |
| `apply_chat_template(messages)` | `str` | Rendered prompt (with the generation prompt) |
| `stats()` | `EngineStats` | |
| `reset_stats()` | None | Zero the counters |
| `set_dispatch(policy, info=None, rounds=None)` | `str` | Switch policy on every rank between scheduler steps; returns the policy in effect |
| `queue_depth()` | `dict` | `waiting`, `running`, `per_rank` |
| `model_info()` | `dict` | Architecture, dtype, device, world size, policies |
| `set_profiling(True)`, `profile_report()` | `dict` | Per-phase MoE timers on this rank (adds synchronization) |
| `close()` / `with Engine(...) as e:` | | Cancels outstanding requests; idempotent |

Rank 0 accepts requests from any number of threads (`Engine.thread_safe` is True): requests go through an internal
queue to one scheduler thread, which batches concurrent requests together.

Prompts are tokenized with special tokens (for example BOS) unless the text already starts with the BOS token or
comes from the chat template, so a rendered chat prompt never receives a second BOS.

### GenerationConfig

`max_new_tokens=128`, `temperature=0.0` (greedy), `top_p=1.0`, `top_k=0` (off), `stop=()` (strings; the stop
string is not included in the text), `seed=None`, `ignore_eos=False`. Invalid values raise `ConfigError`.

Greedy decoding is deterministic. Sampling uses one CPU random generator per request seeded with `seed`, so a seed
reproduces the same tokens for identical logits; logits can differ by floating point noise between batch
compositions, so seeded sampling is not guaranteed to be identical across different batch mixes.

### Response and TokenEvent

`Response`: `request_id`, `text`, `token_ids` (including an end-of-sequence token if one was generated),
`finish_reason` (`stop`, `length`, `cancelled`, `error`), `usage` (`prompt_tokens`, `completion_tokens`,
`total_tokens`), `ttft_s`, `latency_s` (measured on rank 0 from submission).

`TokenEvent`: one per generated token with `token_id >= 0`, `text` (the new text, possibly empty while a
multi-byte character or a possible stop string is incomplete), `index`, and `finished`/`finish_reason` on the last
token event. A request that ends without a token to attach the end to (cancelled, error) ends with a non-token
event: `token_id == -1`, `text == ""`, `finished=True`. The concatenated `text` of all events equals
`Response.text`.

### EngineStats

`requests_completed` (finished with `stop` or `length`), `prompt_tokens`, `completion_tokens`, `uptime_s`,
`mean_ttft_s`, `mean_itl_s` (mean inter-token interval), `tokens_per_s` (completion tokens per second of scheduler
time with work), `world_size`, `dispatch`, `placement`, `moe_imbalance_mean` (max over mean of per-rank expert
load per layer call; None with one process), `gpu_memory_bytes` (peak on rank 0), `dispatch_bytes` and
`combine_bytes` (token activations sent to and expert outputs returned from other ranks, all ranks summed),
`remote_fraction` (share of token-expert assignments computed on another rank).

## Errors

All derive from `ExpertFlowError`:

* `ConfigError`: invalid engine or generation configuration, prompt too long or empty, unknown policy,
  `extra_slots` with one process, world size not matching the launcher, missing `expert_load`.
* `UnsupportedModelError`: architecture other than Qwen3-MoE or Mixtral.
* `UnsupportedHardwareError`: `device="cuda"` without CUDA, more local ranks than GPUs, bf16 on a GPU without bf16,
  weights per rank larger than the GPU.
* `EngineClosedError`: any request after `close()`.

Calling a request method on a rank other than 0 raises `ExpertFlowError`.

## Several processes

```python
engine = Engine.from_pretrained(model)          # every rank
if engine.is_main_process:                      # rank 0
    print(engine.generate("Hello").text)
engine.close()     # rank 0: stops every rank. Other ranks: returns once rank 0 has closed.
```

Launch with `torchrun --nproc_per_node=N script.py`, or with `srun` (set `MASTER_ADDR` and `MASTER_PORT`). The
engine reads `RANK`, `WORLD_SIZE`, `LOCAL_RANK` (or the Slurm equivalents inside an srun step), uses one GPU per
local rank, NCCL on GPUs and gloo on CPU. On MIG slices it sets `NCCL_MULTI_RANK_GPU_ENABLE=1`. Control messages
use a separate gloo group; MoE all-to-all traffic uses the default group. `expertflow.api.worker_main(model, ...)`
is a shortcut that returns the engine on rank 0 and None on other ranks after rank 0 closes.

## How the runtime schedules (expertflow.runtime)

* Data-parallel attention, expert-parallel MoE: each rank keeps its own sequences and one left-padded KV cache
  (transformers `DynamicCache`) with explicit position ids, and holds only its share of the experts.
* Each scheduler step: rank 0 broadcasts admissions and cancellations, then every rank runs a decode pass for its
  active sequences and a prefill pass for newly admitted ones (separate forward passes). A rank with nothing to do
  in a pass runs an empty MoE pass so the all-to-all collectives stay matched.
* Admission happens between steps: a waiting request goes to the least loaded rank with fewer than
  `max_batch_size` sequences. Newly prefilled sequences are concatenated into the batch cache (both caches left
  padded to a common length); finished or cancelled sequences are removed with `batch_select_indices`, and columns
  that became padding for every row are dropped.
* Correctness check: greedy outputs equal a plain transformers decoding loop on the tiny model for several batch
  sizes, staggered lengths and requests admitted mid-decode (`tests/test_runtime.py`), and for two processes with
  `primary` and with `waterfill` plus replicas (`tests/test_api.py`).

Known limitations in v0.1: no chunked prefill (a long prompt is prefilled in one pass); admitting sequences copies
the rank's KV cache (concatenation), and removal compacts it; no paged KV cache; no CUDA graphs; sampling runs on
the CPU per sampled row; per-token timing is measured on rank 0 after each step's gather.

## Status

| Area | Status |
|---|---|
| CPU, one process, tiny demo model | tested (equality with stock transformers) |
| CPU, two processes (gloo), tiny demo model | tested (equality, policy switch, traffic stats) |
| Single GPU, tiny model | test written (`tests/test_gpu_sdk.py`, marker `gpu`), not yet run |
| Several GPUs (NCCL), real models | not yet run with the public API; the research runner that shares the MoE layer has run Qwen3-30B-A3B and Mixtral |
