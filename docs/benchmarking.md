# Benchmarking

`python -m expertflow.bench` measures serving performance in two modes:

* **offline**: drives an in-process engine through `EngineProtocol` (no HTTP). Use it to compare MoE dispatch
  policies on identical work.
* **http**: a streaming load generator for any server that implements the OpenAI completions or chat completions
  streaming API, including `python -m expertflow.server`.

Both write a JSON file (run manifest, per-run summaries, optional per-request records) and a CSV file (one row per
run). The research campaign results under `results/` come from the experiment runner (`expertflow/runner.py`), not
from this tool; this tool is for users who want to measure their own setup.

## Quick start

```bash
# serving-stack smoke test with the deterministic FakeEngine (CPU, no model; numbers are NOT model performance)
python -m expertflow.bench offline --fake --dispatch primary,round_robin --num-requests 64 --concurrency 1

# dispatch comparison on a real model, engine-side batching, two ABBA repeats
python -m expertflow.bench offline --model Qwen/Qwen3-30B-A3B-Instruct-2507 --device cuda --dtype bfloat16 \
    --dispatch primary,waterfill --exec-mode batch --workload synthetic --input-len 512 --output-len 128 \
    --num-requests 256 --repeats 2 --out results/bench/qwen-dispatch

# load test a running server with open-loop Poisson arrivals at 2 requests/s
python -m expertflow.server --model Qwen/Qwen3-30B-A3B-Instruct-2507 &
python -m expertflow.bench http --url http://127.0.0.1:8000 --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --endpoint chat --rate 2 --concurrency 64 --num-requests 200 --output-len 128 --out results/bench/qwen-http
```

`examples/benchmark.py` wraps these commands. `slurm/bench-serving.sbatch` runs the offline comparison and an HTTP
rate sweep on one GPU node.

## Workloads

| Option | Meaning |
|---|---|
| `--workload fixed` | 16 built-in prompts (explanation, code, math, translation), cycled |
| `--workload synthetic --input-len L --output-len O --len-jitter J` | Prompts of about L words from a fixed vocabulary; prompt and output budgets scaled by a seeded uniform factor in [1 - J, 1 + J] |
| `--workload jsonl --dataset FILE` | One JSON object per line with `prompt` or `messages`, optional `max_tokens` |
| `--workload shift --shift-lens L1,L2,...` | Prompt-length shift trace: consecutive equal phases, phase j uses prompts of exactly Lj words |
| `--num-requests N`, `--seed S` | Size and seed; the same seed gives the same items and arrival times |
| `--warmup K` | K short requests before each measured run, excluded from results |
| `--repeats R` | Repeat each policy; the policy order alternates (A B, B A, ...) to balance drift |

Arrival process:

* **Closed loop** (default): `--concurrency C` clients each send the next request when their previous one finishes.
* **Open loop**: `--rate λ` gives Poisson arrivals at λ requests/s (`--rate inf` sends everything at t = 0).
  `--concurrency` then caps requests in flight; requests that wait for a free slot keep their scheduled arrival time,
  so the wait counts toward TTFT and overload is not hidden (no coordinated omission).
* **Bursty open loop**: `--rate λ --burstiness B` draws the gaps from a gamma distribution with shape B and the same
  mean 1/λ (coefficient of variation 1/sqrt(B)); B = 1 is Poisson, B < 1 clusters arrivals into bursts.

The workload hash in the manifest identifies the exact item list. Every policy in one invocation receives the same
items.

Output lengths are budgets (`max_tokens`); a request may stop earlier at an end-of-sequence token. Throughput uses
the tokens actually generated.

## Offline mode

| Option | Meaning |
|---|---|
| `--fake` | Use `FakeEngine`: deterministic echo, configurable `--fake-token-delay`; measures the harness only |
| `--model`, `--revision`, `--dtype`, `--device`, `--max-batch-size`, `--max-seq-len` | Engine configuration |
| `--dispatch a,b,c` | Policies to compare: `auto`, `primary`, `hash`, `round_robin`, `local`, `greedy`, `waterfill` |
| `--placement`, `--extra-slots` | Expert placement and replica budget |
| `--exec-mode stream` | One `engine.stream` per request on worker threads: per-token timing |
| `--exec-mode batch` | `engine.generate(list)` in chunks of `--max-batch-size`: engine-side batching; per-token timing unavailable, TTFT only when the engine reports `Response.ttft_s` |

With `--exec-mode stream`, `--concurrency` above 1 calls the engine from several threads and is refused unless the
engine declares `thread_safe = True`. In batch mode one `GenerationConfig` applies per chunk, using the largest
`max_tokens` in the chunk.

If the engine has `set_dispatch(policy)` the same loaded engine is reused across policies; otherwise a new engine is
built per policy. If it has `reset_stats()`, engine statistics are reset after warmup; otherwise `engine_stats` are
cumulative since the engine was built.

## HTTP mode

| Option | Meaning |
|---|---|
| `--url`, `--model` | Server base URL and served model name |
| `--endpoint completions` or `chat` | Which API to call; chat wraps prompts as a single user message |
| `--api-key-env VAR` | Environment variable that holds the bearer token (default `EXPERTFLOW_API_KEY`); the key is never written to results |
| `--no-usage` | Do not send `stream_options.include_usage` (for servers that reject it) |
| `--ignore-eos` | Send `ignore_eos: true` (accepted by ExpertFlow and vLLM) so each request generates exactly `max_tokens`; the summary reports `budget_mismatch`, the successful requests that did not |
| `--engine-label NAME` | Name of the serving engine; recorded as `manifest.engine`, the run label and the `engine` column of rescore output |
| `--engine-info FILE` | JSON object describing the server (version, launch flags, GPU, dtype, revision); copied into `manifest.engine_info` and used by `expertflow.bench.crosscheck` |
| `--nvml-devices cuda` or `0,1` | Sample GPUs on this host (only meaningful when the server runs on the same machine) |
| `--nvml-devices all` | Sample every NVML device visible to the client without creating a CUDA context |
| `--timeout` | Client timeout per request in seconds |

Every request streams. Token counts come from the server's final usage chunk; without usage the tool counts non-empty
content chunks and sets `tokens_from_chunks: true`. HTTP errors (including 429 backpressure) are recorded as failures
with their status and error code, and are never retried. An error event inside the stream (`{"error": {...}}`, the
format vLLM uses) also fails the request. `chunks_per_token` in the summary is content chunks per server-counted
token; ITL equals inter-token latency only when it is 1.

The same request body goes to every server, so exports from ExpertFlow, vLLM or any other engine with this API
subset are scored the same way. Before comparing engines, run
`python -m expertflow.bench.crosscheck A.json B.json`: it checks that the workload hash, arrival settings, sampling,
per-request budgets and server-reported prompt token counts agree. See [baselines.md](baselines.md).

## Metrics

All latencies are reported in milliseconds with `count`, `mean`, `p50`, `p90`, `p95`, `p99`.

| Metric | Definition |
|---|---|
| TTFT | First token (HTTP: first non-empty content chunk) minus the scheduled arrival time |
| ITL | Gap between consecutive tokens of a request (HTTP: between content chunks; one chunk per token on ExpertFlow) |
| TPOT | (last token - first token) / (output tokens - 1), for requests with at least 2 output tokens |
| TPOT_end | (end of stream - first token) / (output tokens - 1): robust when the last tokens decode to no text and send no chunk |
| E2E | Completion time minus scheduled arrival |
| Queue | Time the request was handed to the engine or sent, minus scheduled arrival (client side) |
| Output tok/s | Output tokens of successful requests / elapsed wall time |
| Output tok/s/GPU | Output tok/s divided by `--num-gpus` (offline: engine `world_size` on GPU); null when unknown |
| Total tok/s | (prompt + output tokens) / elapsed, when prompt token counts are known |
| Req/s | Successful requests / elapsed |
| Goodput | Requests that met both `--slo-ttft-ms` and `--slo-tpot-ms` per second, plus attainment = met / all requests (failures count as misses) |

Elapsed time runs from the start of the run (first scheduled arrival) to the last completion.

**Sample size rules.** A percentile is reported only with enough samples: p90 needs 10, p95 needs 20, p99 needs 100.
Otherwise the value is `null` and `reasons` explains why. The implementation reuses `expertflow.metrics.describe`, the
same function used by the research reports.

**Comparisons.** The `comparison` block averages each policy over repeats and divides throughput by the first
policy's. It is descriptive only. Run-to-run noise on shared clusters can exceed the differences between dispatch
policies; use enough repeats and a paired test (`lab/gate.py`) before claiming that one policy is faster.

## Hardware, energy and cost

* **GPU utilization and memory** are sampled through NVML at 10 Hz on the devices visible to the process (matched by
  UUID, because NVML indices ignore `CUDA_VISIBLE_DEVICES`). Memory is device level and includes other processes.
* **Energy** comes only from NVML's total energy counter (`nvmlDeviceGetTotalEnergyConsumption`) as the difference
  between the start and end of the measured run. When the counter is not supported, NVML is unavailable, the device is
  a MIG slice (board power is shared) or the run uses the FakeEngine, energy is reported as
  `{"state": "unavailable", "reason": ...}`. Power is never estimated from TDP or utilization.
* **Engine statistics** (`EngineStats`): MoE imbalance (`moe_imbalance_mean`, max over mean rank load per layer step)
  and engine GPU memory are copied when the engine reports them, otherwise `null`. Dispatch and combine byte counters
  are included when the engine exposes `dispatch_bytes`, `combine_bytes` or `remote_fraction`.
* **Cost** is computed only from a price you supply: `--gpu-hour-usd P` gives P x GPUs x wall time, plus USD per
  million output tokens. It is always labelled `"state": "estimate"` and excludes idle time, storage, networking and
  host costs. Without `--gpu-hour-usd` it is `unavailable`.

## Output files

`<out>.json`:

```json
{
  "manifest": {"tool": "expertflow.bench", "schema": 1, "mode": "offline", "engine": "expertflow",
               "created_utc": "...", "argv": [...], "config": {...},
               "workload": {"kind": "synthetic", "n": 256, "seed": 0, "hash": "...", "arrival": "closed_loop"},
               "software": {"python": "3.11.x", "packages": {"torch": "...", "transformers": "..."}},
               "hardware": {"cpu_count": 64, "cuda_devices": ["..."]}, "git": {"commit": "...", "dirty": false},
               "notes": []},
  "runs": [{"label": "...", "dispatch": "primary", "repeat": 0,
            "summary": {"requests": 256, "completed": 256, "output_tok_s": 0.0, "ttft_ms": {...}, "slo": {...}},
            "engine_stats": {...}, "gpu": {"utilization": {...}, "memory": {...}, "energy": {...}},
            "cost": {"state": "estimate", "usd": 0.0}, "records": [...]}],
  "comparison": {"note": "descriptive only; ...", "policies": {"primary": {...}, "waterfill": {...}}}
}
```

The JSON is strict (no `NaN`; unknown values are `null`). `<out>.csv` has one row per run with flattened summary
columns such as `output_tok_s`, `ttft_ms.p50` and `slo.attainment`; empty cells mean null. The manifest records no
host names and no API keys.

## Reproducibility checklist

1. Pin the model revision (`--revision`) and record the code commit (the manifest does this when run from a Git
   checkout).
2. Keep `--seed`, the workload options and `--warmup` fixed across compared runs.
3. Use `--repeats 2` or more so the ABBA order balances drift, and report all runs, not the best.
4. Report P99 only when `count >= 100`.
5. Quote throughput together with the latency distribution and SLO attainment at the same load.

## Score multiple deadlines from one run

Keep per-request records enabled. Use streaming and request server usage counts for HTTP.
Pick primary latency targets before testing. The example pairs below are illustrative.

```bash
python -m expertflow.bench.rescore results/bench/run.json \
  --target 250,25 --target 500,50 --target 1000,100 > deadlines.csv
```

Each pair specifies maximum time to first token and maximum average time per subsequent token
in milliseconds. Each CSV row covers one original policy, repeat and target. A blank percentile
means insufficient samples. A single output token needs only the first deadline. Successful requests
with missing required timing or unknown HTTP token counts are unmeasured and remain in the denominator.
Goodput is a lower bound when unmeasured is positive. Batch mode cannot establish multi-token goodput.
An HTTP stream ending without a finish reason or [DONE] is a failure. The rescorer rejects successful
HTTP records lacking server usage or termination evidence, including ambiguous older exports.

This changes only the scoring rule. If a scheduler uses the deadline to change execution, rerun
inference for each such setting. Keep model revision, hardware, workload hash, arrival settings and
sampling fixed when comparing policies. An identical workload hash alone does not establish equivalence.
These descriptive scores do not replace the sealed research evaluation or validate answer quality.
