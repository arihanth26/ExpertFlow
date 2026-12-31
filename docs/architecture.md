# Architecture

ExpertFlow runs a Mixture-of-Experts language model across several GPUs (ranks) with data-parallel attention and
expert-parallel MoE layers. Its research question is whether replicas of busy experts, and moving them when it pays
off, reduce the cost of uneven expert load. This page describes the modules and how data moves through them.

For the user-facing layers (Python API, `expertflow` CLI, HTTP server, benchmarks) see [api.md](api.md),
[cli.md](cli.md), [server.md](server.md) and [benchmarking.md](benchmarking.md). They are built on the engine
described here and share the types in `expertflow/api_types.py`.

## Parallel layout

```
            rank 0                      rank 1                    ...   rank R-1
  +--------------------------+  +--------------------------+       +------------------+
  | embeddings, attention,   |  | embeddings, attention,   |       |  (full copy of    |
  | norms, routers, LM head  |  | norms, routers, LM head  |       |   non-expert      |
  | (full copy)              |  | (full copy)              |       |   weights)        |
  | KV cache for own requests|  | KV cache for own requests|       |                   |
  +--------------------------+  +--------------------------+       +------------------+
  | expert slots 0..S-1      |  | expert slots 0..S-1      |       | expert slots      |
  | (primary copies plus     |  | (primary copies plus     |       |                   |
  |  replicas of hot experts)|  |  replicas of hot experts)|       |                   |
  +--------------------------+  +--------------------------+       +------------------+
                 \___________ all-to-all per MoE layer (NCCL or gloo) ____________/
```

- **Attention is data parallel.** Each rank serves its own requests and keeps their KV cache.
- **Experts are sharded.** Each rank has `S` expert slots per MoE layer. A placement assigns a logical expert to every
  slot; each expert has one primary copy and possibly replicas on other ranks. No rank holds two copies of one expert.
- **Topology awareness is currently rank-level.** Dispatch can prefer a replica on the token's own rank (`local`), and
  placement balances load across ranks. Node boundaries and link bandwidths are not modeled yet (everything measured so
  far is single node).

## One MoE layer step (`expertflow/ep.py`)

```
router (fp32 softmax, top-k)
  -> count exchange (optional: all-gather of per-expert counts for global water-fill)
  -> replica choice (dispatch policy)
  -> pack tokens by destination (rank, slot)
  -> all-to-all of counts, then all-to-all of hidden states
  -> grouped expert compute per slot: down(silu(gate(x)) * up(x))
  -> all-to-all back to the source rank
  -> combine in router order, accumulated in fp32
```

The only host synchronization is one small copy of counts per layer to size the variable all-to-all (the `greedy`
reference policy adds a host round trip; the other policies decide on the device). Optional profiling marks each phase
with CUDA events (`PHASES` in `ep.py`).

Replica choice never changes which expert processes a token, the expert's weights, or the combine order. That is the
correctness invariant tested against the CPU reference (`expertflow/reference.py`) and the stock model.

### Weight migration

Changing a placement is two-phase. `stage` copies the weights for changed slots into separate buffers with
point-to-point transfers and verifies checksums on every rank. `commit` installs them between steps. If any rank fails,
every rank keeps the old placement (rollback). Old weights are not touched until commit.

## Modules

### Engine core

| Module | Role |
|---|---|
| `expertflow/model.py` | Builds the expert-parallel model from a Hugging Face checkpoint: creates the Transformers model on the meta device, loads non-expert weights, reads only this rank's expert tensors from the `safetensors` shards, and replaces each MoE block with `EPMoE`. Supports Qwen3-MoE and Mixtral layouts. Also writes tiny random checkpoints for tests |
| `expertflow/ep.py` | `EPMoE`, the distributed MoE layer described above; `EPContext` (rank, world size, device, process group, valid-token mask, route recording) |
| `expertflow/dispatch.py` | Replica dispatch policies. NumPy reference versions with exact semantics (tests, CPU replay) and `TorchDispatcher`, the vectorized on-device versions |
| `expertflow/placement.py` | `Placement` (a `[R, S]` slot table), placement policies (uniform, prefix-fit greedy replication, EPLB, peak), slot alignment and move lists, exact min-max load by flow, exhaustive search for tiny instances |
| `expertflow/controller.py` | Cost model and placement controller: moves weights only when the predicted saving over a horizon beats the measured cost of moving them. Coefficients are fitted from calibration runs only |
| `expertflow/engine.py` | Lockstep serving loop: open-loop arrivals, static batching per rank, prefill and greedy decode, idle ranks run empty MoE steps so collectives stay matched, per-token timing and per-layer statistics |
| `expertflow/reference.py` | Pure CPU reference for gather, expert compute and weighted combine |
| `expertflow/api_types.py` | Public configuration, result and error types; `EngineProtocol`, the interface the server and benchmarks use |

### Measurement and research pipeline

| Module | Role |
|---|---|
| `expertflow/workloads.py` | Deterministic workload scenarios (fixed, stable, natural, burst, shift, reversal) from partitioned prompts, with scheduled arrival times and fixed output lengths so every arm gets identical work |
| `expertflow/metrics.py` | Metric definitions: TTFT, inter-token latency, TPOT, end-to-end latency, queue wait, percentiles with minimum sample counts |
| `expertflow/quality.py` | Lockstep quality benchmarks (MMLU, HellaSwag, GSM8K, WikiText-2 perplexity), paired differences, logit agreement |
| `expertflow/telemetry.py` | NVML power sampling per device |
| `expertflow/plans.py` | Experiment plans: ordered, content-addressed blocks per model |
| `expertflow/runner.py` | Executes plan blocks inside one allocation across all ranks, writes one result file per block atomically, resumes after interruption, respects the allocation deadline |
| `expertflow/select.py` | Paired statistics over independent matched sets and the automatic development freeze |
| `expertflow/report.py` | Summaries, gate input tables, quality merging, gate execution |
| `lab/gate.py` | The predeclared paired bootstrap gate, included unchanged from the research kit |
| `expertflow/campaign.py` | Splits a plan into short parallel Slurm shards under per-job scheduler limits |
| `expertflow/cli.py` | `ef`: research pipeline commands (doctor, prepare, plan, submit, status, resume, collect, summarize) |
| `expertflow/prepare_data.py`, `stage.py`, `pilot.py`, `smoke.py`, `nccl_probe.py`, `testing.py` | Data preparation, verified weight staging, environment pilot, local smoke test, NCCL bandwidth probe, multi-process CPU test harness |

## Data flow of a research campaign

```
data/manifest.json --ef prepare--> data/prepared/ (not in Git)
expertflow/plans.py --ef plan--> plans/<model>-<hash>.json --campaign.py--> plans/shards/*.json
ef submit --> Slurm jobs (slurm/run.sbatch) --> runner.py on every rank
     runner: stage weights -> build model -> for each block: apply arm (placement, dispatch, controller)
             -> engine.run(workload) -> metrics -> runs/<run>/blocks/<block>.json (raw, not in Git)
ef collect --> results/raw/ (not in Git)
ef summarize --> report.py + select.py + lab/gate.py --> results/summary/<run>/*.json, *.csv (in Git)
```

Raw block records contain per-item evaluation answers and host names, so only the summaries are published. Host names
in summaries are replaced by anonymous labels.

## Testing layers

| Layer | Where | What it checks |
|---|---|---|
| Unit and property tests | `tests/test_core.py` | placements, dispatch policies against NumPy references, water-fill, migration moves |
| Distributed layer | `tests/test_dist.py`, `expertflow/testing.py` | `EPMoE` with 1, 2 and 4 gloo ranks against a dense reference, including migration and rollback |
| Model equivalence | `tests/test_model.py` | the expert-parallel model against stock Transformers on tiny Qwen3-MoE and Mixtral checkpoints |
| Reporting | `tests/test_report.py`, `lab/test_gate.py` | gate inputs, exclusion rules, the gate itself |
| Packaging | `tests/test_packaging.py` | wheel and sdist contents, install into a fresh environment, entry points |
| GPU | marker `gpu` | real NCCL runs; not part of hosted CI |
