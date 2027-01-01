# External baselines

This page describes how ExpertFlow is compared with other serving engines: what is matched, the exact commands, what
the comparison can and cannot show, and where results are written. It describes a method. No baseline numbers are
reported here until the runs described below have finished and their cross-checks pass.

## Two kinds of comparison

**Complete-engine comparison.** Each engine runs as its own OpenAI-style HTTP server with its own scheduler, kernels,
memory manager and HTTP stack. One client (`python -m expertflow.bench http`) sends the identical workload to each
server. This answers "how does the whole system behave under this load". It cannot attribute a difference to any one
component: vLLM differs from ExpertFlow in batching, attention kernels, fused MoE kernels, CUDA graphs and more.

**Algorithm comparison.** Dispatch and placement policies inside ExpertFlow are compared with the offline driver
(`python -m expertflow.bench offline --dispatch a,b`) or the research runner, on the same loaded engine, with
paired repeats. That isolates the policy. It is a different question and is never mixed with the engine comparison.

The `hf-reference` engine sits between the two: it is stock Transformers `generate` (batch size 1, no continuous
batching) behind ExpertFlow's own HTTP server. ExpertFlow against `hf-reference` therefore shares the HTTP layer
and differs in the model executor and scheduler only.

## Engines

| Label | Server | Notes |
|---|---|---|
| `expertflow` | `python -m expertflow.server` | Engine max batch size 32 (`EF_MAX_BATCH`), server `--max-concurrency` 64 so concurrent requests reach the engine's batcher; one GPU (the HTTP server has no multi-process launcher yet) |
| `vllm` | `vllm serve` | `--generation-config vllm` so the checkpoint's sampling defaults (temperature 0.7, top_p 0.8, top_k 20 for this model) cannot apply; `--tensor-parallel-size NUM_GPUS`, optional `--enable-expert-parallel`; other settings at vLLM defaults (including automatic prefix caching, CUDA graphs and its default GPU memory reservation), recorded in `engine.json` and the server log |
| `hf-reference` | `python -m expertflow.bench.hf_reference` | `AutoModelForCausalLM.from_pretrained(..., dtype=bfloat16)` and one `generate` per request; requests are served one at a time, so queueing shows up in TTFT |
| `sglang` | not run | See "SGLang" below |

## Matching rules

A pair of runs is a comparison only when all of these hold. `python -m expertflow.bench.crosscheck` checks every item
that the exports can prove and reports the rest as unknown.

| Rule | How it is enforced |
|---|---|
| Same model and revision | `Qwen/Qwen3-30B-A3B-Instruct-2507` at `0d7cf23991f4`, staged once per job to node-local disk with `python -m expertflow.stage` (every LFS file verified by sha256); every engine loads that directory and serves it under the same model name. The full revision is in `engine.json` |
| Same tokenizer and chat template | All engines read the tokenizer files of the staged directory (hash in `engine.json`). crosscheck compares the server-reported prompt token count of every request; any difference fails |
| Same precision | bf16 weights and activations on every engine |
| Same prompts and arrival schedule | One `expertflow.bench` workload per setting with a fixed seed; the workload hash covers every prompt, output budget and arrival time and must be equal |
| Equal work | `max_tokens` equal per request and `ignore_eos: true`, so every request generates exactly its budget on every engine; crosscheck fails if any successful request produced a different number of tokens |
| Same sampling | Greedy (`temperature: 0`), the same per-request seed, no top_p/top_k in the request |
| Same concurrency | Closed loop: the same number of client workers. Open loop: the same Poisson or gamma arrivals and the same client cap (256 in flight) |
| Same hardware | Same GPU model and count. The sbatch records the GPU and refuses to add results to a directory whose `campaign.json` names different hardware or settings. Pin the type at submission (`--gres=gpu:h200:1`) |
| Same client | `expertflow.bench http` on the same node, talking to `127.0.0.1`; the client has no CUDA device of its own |
| Termination evidence | Every successful request has a server usage block and a finish reason or `[DONE]`; the rescorer rejects exports without it |

Server-side batch limits are engine configuration, not workload. They are recorded (`launch` in `engine.json`) and
reported with the results; they differ by engine because the engines are different systems.

## Workloads

Each engine runs the same settings (defaults in `slurm/v3/baseline-serving.sbatch`):

| Setting | Arrivals | Prompts |
|---|---|---|
| `closed-c1`, `closed-c8`, `closed-c32` | closed loop, 1 / 8 / 32 clients | synthetic, 256 words |
| `poisson-r1`, `poisson-r2`, `poisson-r4` | Poisson at 1 / 2 / 4 requests/s, at most 256 in flight | synthetic, 256 words |
| `bursty` | gamma inter-arrival gaps, shape 0.25 (coefficient of variation 2), mean 2 requests/s | synthetic, 256 words |
| `shift` | Poisson at 1 request/s | four consecutive phases of 64, 1024, 128 and 2048 words |

Every setting has 200 measured requests (p99 needs at least 100), 128 output tokens, 4 warmup requests that are not
measured, and its own seed, so no prompt repeats across the settings of one server lifetime (a prefix cache would
otherwise reward the later settings). The seeds are the same for every engine. Throughput and latency below an
engine's capacity and above it are both informative: open-loop runs above capacity show queueing in TTFT, because
TTFT is measured from the scheduled arrival time, not from when the request was sent.

## Commands

Harness check on one full GPU (20 requests per setting, vLLM and ExpertFlow):

```bash
EF_ROOT=/path/to/code OUT=/path/to/results/smoke SMOKE=1 ENGINES="vllm expertflow" \
  sbatch --export=ALL --gres=gpu:1 --time=00:40:00 slurm/v3/baseline-serving.sbatch
```

Full single-GPU campaign. Submit the jobs one after another (each resumes where the previous one stopped) and keep
the GPU type and `OUT` fixed:

```bash
export EF_ROOT=/path/to/code OUT=/path/to/results/h200x1
ENGINES=vllm sbatch --export=ALL --gres=gpu:h200:1 slurm/v3/baseline-serving.sbatch
ENGINES=expertflow sbatch --export=ALL --gres=gpu:h200:1 slurm/v3/baseline-serving.sbatch   # repeat until complete
ENGINES=hf-reference SETTINGS_hf_reference="closed-c1" sbatch --export=ALL --gres=gpu:h200:1 \
  slurm/v3/baseline-serving.sbatch
```

vLLM on 4 GPUs with tensor parallelism and expert parallelism (vLLM only; results go to a separate `OUT`):

```bash
OUT=/path/to/results/h200x4-vllm NUM_GPUS=4 VLLM_EP=1 ENGINES=vllm \
  sbatch --export=ALL --gres=gpu:h200:4 slurm/v3/baseline-serving.sbatch
```

Manual run against any server:

```bash
python -m expertflow.bench http --url http://127.0.0.1:PORT --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --endpoint chat --ignore-eos --engine-label vllm --engine-info engine.json --nvml-devices 0 \
  --workload synthetic --input-len 256 --output-len 128 --num-requests 200 --concurrency 8 --seed 1 \
  --out results/vllm-closed-c8
python -m expertflow.bench.rescore results/vllm-closed-c8.json --target 250,25 --target 500,50 --target 1000,100
python -m expertflow.bench.crosscheck results/vllm-closed-c8.json results/expertflow-closed-c8.json
```

The job is resumable: a setting whose `<engine>/<setting>.json` exists is skipped. Before each setting the job
estimates its duration from that engine's finished settings (`python -m expertflow.bench.walltime`) and defers it
to the next job if it cannot finish before the time limit, rather than being killed half way. A run during which the
server died is kept as `<setting>.failed-<job>.json` and is not counted as done.

## Output layout

```
OUT/
  campaign.json                GPU, model revision, tokenizer hash, workload parameters (the lock)
  job-<id>.jsonl               one line per event: staging, server ready, setting start/end, deferrals
  env-<id>/                    nvidia-smi -L, topology (topo -m), P2P matrix, clocks, software versions, stage report
  <engine>/engine.json         engine version, launch flags, readiness time, GPU, dtype, revision, tokenizer hash
  <engine>/<setting>.json      expertflow.bench export: manifest (engine label, engine_info, workload hash,
                               generation settings), summary, NVML memory and utilization, per-request records
  <engine>/<setting>.csv       one row per run
  <engine>/<setting>.targets.csv   rescored at 250/25, 500/50 and 1000/100 ms (TTFT/TPOT)
  <engine>/server-<id>.log     server log
  crosscheck-<setting>.json    matching report across the engines that finished the setting
  summary.csv                  python -m expertflow.bench.collect OUT: one row per engine and setting, with the
                               crosscheck verdict of the setting on every row
```

## What is and is not comparable

* Throughput, TTFT, TPOT, ITL and SLO attainment at the same setting and hardware are comparable across engines once
  crosscheck passes.
* ITL is measured between content chunks. `chunks_per_token` in the summary shows how many tokens each chunk carries
  on average; when it is below 1 (tokens that decode to no text, such as special tokens generated with
  `ignore_eos`) use `tpot_end_ms`, which is timed to the end of the stream, rather than `tpot_ms`.
* GPU memory from NVML is device-level memory in use. vLLM reserves most of the device for its KV cache
  at start-up whatever the load, so memory is reported per engine, never compared as "memory needed".
* GPU utilization from NVML is the fraction of time a kernel was running, not how much of the GPU it used.
* Energy is reported only where NVML's energy counter exists; it is never estimated.
* Results on one GPU model do not transfer to another.
* Output text is not compared. Greedy outputs of different engines can diverge after a few tokens because bf16
  kernels differ; `ignore_eos` also makes the text after the first end-of-sequence token meaningless. Quality is
  measured separately (docs/correctness.md).
* ExpertFlow's HTTP server runs one process on one GPU. Multi-GPU ExpertFlow (expert parallel through `torchrun`) is
  measured with the offline driver and the research runner, which is an algorithm comparison; a multi-GPU vLLM run
  is reported as a vLLM result only, not as a comparison with ExpertFlow over HTTP.

## SGLang

SGLang was not run. Checked on the cluster's Python 3.11 environment (torch 2.14.0 with CUDA 13.0, Transformers
5.25.1): the current SGLang release (1.0.1) pins `torch==2.15.0`, `transformers==5.19.0`, `flashinfer_python==0.7.7`
and `sglang-kernel==0.4.12` (which itself pins `torch==2.15.0`), and releases 0.5.22 to 1.0.0 pin `torch==2.14.1`.
No release pins the installed torch, so SGLang cannot run beside the installed vLLM without replacing torch, and its
dependencies (DeepEP, DeepGEMM, the CUTLASS DSL, TileLang, NVSHMEM and the CUDA toolkit with nvcc) are well
beyond the available shared storage. Running it would need its own environment, for example built on node-local
disk inside each job. The client and the rescorer need no change for SGLang: it accepts the same request fields
(`ignore_eos`, `stream_options.include_usage`) and streams the same chunk format.

## Status

Nothing in this page is a measured result yet. Results will be added to `EXPERIMENT_STATUS.md` and the results pages
only after the runs complete, the cross-checks pass and the numbers have been reviewed.
