# Configuration

ExpertFlow is configured in three places: the public configuration types (used by the Python API, the CLI and the
server), environment variables (used by the distributed runtime), and the research pipeline settings (plans and
cluster settings). The Python API and the CLI flags that map onto these types are documented in [api.md](api.md) and
[cli.md](cli.md).

## Public configuration types

Defined in `expertflow/api_types.py`. They are plain frozen dataclasses with no dependencies, shared by every
component.

### `EngineConfig`

| Field | Default | Meaning |
|---|---|---|
| `model` | required | Hugging Face repository ID or local checkpoint directory |
| `revision` | `None` | Hub revision (commit hash recommended for reproducibility) |
| `dtype` | `"auto"` | `auto`, `bfloat16`, `float16` or `float32` |
| `device` | `"auto"` | `auto`, `cuda` or `cpu` |
| `max_batch_size` | `16` | maximum concurrent sequences per rank |
| `max_seq_len` | `4096` | prompt plus completion length limit |
| `parallel` | `ParallelConfig()` | see below |
| `moe` | `MoEConfig()` | see below |
| `trust_remote_code` | `False` | never needed for the supported architectures; leave off |

### `ParallelConfig`

| Field | Default | Meaning |
|---|---|---|
| `expert_parallel` | `True` | shard experts across ranks; attention is data parallel (each rank serves its own requests) |
| `world_size` | `None` | number of ranks; `None` reads the launcher (`torchrun`, `srun`) or uses 1 |
| `backend` | `None` | `None` picks NCCL on CUDA and gloo on CPU |

### `MoEConfig`

| Field | Default | Meaning |
|---|---|---|
| `dispatch` | `"auto"` | replica dispatch policy (table below). `auto` resolves to the safe default `primary` |
| `placement` | `"uniform"` | expert placement policy (table below) |
| `extra_slots` | `0` | replica budget: extra expert slots per layer across all ranks. With `0` there are no replicas and every dispatch policy behaves like `primary` |
| `dispatch_info` | `"global"` | what the water-fill policy sees: `global` (all ranks' counts this step, one small all-gather), `local` (own rank only), `stale` (previous step's global counts) |
| `dispatch_rounds` | `8` | iterations of the bounded parallel water-fill |

Dispatch policies (`expertflow/dispatch.py`):

| Policy | Behavior | Status |
|---|---|---|
| `primary` | always the primary copy (no replica use) | safe default |
| `hash` | multiplicative hash of the token index modulo the replica count (the scheme used by vLLM's expert load balancer) | experimental |
| `round_robin` | rotate across replicas by occurrence | experimental |
| `local` | prefer a replica on the token's own rank, otherwise round robin | experimental |
| `greedy` | exact sequential greedy assignment to the least-loaded replica, computed on the host (adds a device-to-host copy per layer; a reference point, not meant for serving) | experimental |
| `waterfill` | bounded parallel water-filling of per-replica load on device, no host synchronization | experimental |

Placement policies (`expertflow/placement.py`):

| Policy | Behavior |
|---|---|
| `uniform` | contiguous blocks of experts per rank; extra slots hold copies of the preceding rank's experts in ID order (load-oblivious reference) |
| `prefix` | replica counts from observed expert loads (greedy, highest load per copy first), then longest-processing-time packing onto ranks |
| `eplb` | DeepSeek EPLB policy (vLLM's implementation when importable, otherwise an own reimplementation; the result records which ran) |
| `peak` | the same replication fitted to the single busiest step (peak-load baseline) |

The research campaign found no dispatch or placement policy that qualified under its predeclared rules on the tested
hardware (see the [README](../README.md) and [limitations](limitations.md)), which is why `auto` resolves to
`primary` and `uniform`.

### `GenerationConfig`

| Field | Default | Meaning |
|---|---|---|
| `max_new_tokens` | `128` | completion length limit |
| `temperature` | `0.0` | `0` means greedy decoding |
| `top_p` | `1.0` | nucleus sampling threshold, in (0, 1] |
| `top_k` | `0` | `0` disables top-k filtering |
| `stop` | `()` | stop strings |
| `seed` | `None` | sampling seed |

## Environment variables

### Distributed runtime

| Variable | Used by | Meaning |
|---|---|---|
| `RANK`, `WORLD_SIZE`, `LOCAL_RANK` | runner | set by `torchrun`; take precedence over the Slurm variables |
| `SLURM_PROCID`, `SLURM_NTASKS`, `SLURM_LOCALID` | runner | used when launched with `srun` |
| `MASTER_ADDR`, `MASTER_PORT` | PyTorch | rendezvous address for `torch.distributed` |
| `CUDA_VISIBLE_DEVICES` | runner | with MIG, set one MIG UUID per rank and `LOCAL_RANK=0` (see [troubleshooting](troubleshooting.md)) |
| `NCCL_MULTI_RANK_GPU_ENABLE` | NCCL | must be `1` when several ranks use slices of the same physical GPU; set automatically when MIG devices are detected |
| `EF_NCCL_TIMEOUT_MIN` | runner | NCCL collective timeout in minutes (default `20`) |
| `TORCH_NCCL_ASYNC_ERROR_HANDLING` | PyTorch | set to `1` so a failed rank stops the job instead of hanging |
| `EF_DEBUG_SYNC` | `ep.py` | `1` adds device synchronization in the MoE layer for debugging (slow) |
| `OMP_NUM_THREADS` | PyTorch | CPU threads per process; keep it small when running several CPU ranks |

### Models and data

| Variable | Meaning |
|---|---|
| `HF_HOME` | Hugging Face cache location (put it on a large, fast disk; on clusters use node-local scratch) |
| `HF_HUB_OFFLINE` | `1` to forbid network access after weights are staged |
| `HF_TOKEN` | only needed for gated models; never commit it |

### Server

| Variable | Meaning |
|---|---|
| `EXPERTFLOW_API_KEY` | bearer token for the HTTP server (preferred over `--api-key`, which is visible in the process list); required for non-loopback binds and by the container entrypoint; see [server.md](server.md) |
| `EXPERTFLOW_MODEL` | container only: model the entrypoint passes to `expertflow serve` when the command has no `--model` |
| `EXPERTFLOW_CACHE` | where the built-in demo model `expertflow/tiny-random-moe` is generated (default `$XDG_CACHE_HOME/expertflow` or `~/.cache/expertflow`) |

## Research pipeline settings

The research pipeline (`ef` command, `expertflow/cli.py`) needs a source checkout.

- **Plans** (`plans/*.json`) are generated by `ef plan` from `expertflow/plans.py` and are content addressed: a plan's
  file name contains the hash of its contents, and each block result records the hash of the block that produced it.
  Do not edit plans by hand.
- **Cluster settings** live in `ops/remote.json`, which is ignored by Git:

  ```json
  {"host": "<login host>", "user": "<your user>", "root": "<remote working directory>", "account": "<slurm account>", "qos": "<slurm qos>"}
  ```

- **Slurm scripts** in `slurm/` contain the account and QOS lines of the cluster used for the campaign. Edit the
  `#SBATCH --account` and `--qos` lines for your cluster.
- **Controller presets** (`expertflow/controller.py`, `POLICY_PRESETS`): `conservative`, `speed`, `smoothed`,
  `guard3`, `noguard`, and the ablation `nocharge`. Each sets the averaging window, the weight on measured migration
  cost and the required predicted improvement before weights are moved.
- **Predeclared evaluation rules** (`expertflow/select.py`, `expertflow/report.py`, `lab/gate.py`) are fixed before
  results are seen. Changing them invalidates comparisons with the published results.
