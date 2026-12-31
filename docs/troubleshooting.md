# Troubleshooting

Problems met during development and the research campaign, with fixes. If your problem is not here, open an issue
with the information requested in the bug report template.

## Installation

**`pip install expertflow` installed something else.** The `expertflow` name on PyPI belongs to an unrelated project.
Uninstall it (`pip uninstall expertflow`) and install this project from source; see [installation](installation.md).

**pip downloads a large CUDA PyTorch build on a CPU machine.** Install PyTorch first from the CPU index
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`), then install ExpertFlow.

**`ImportError: pyarrow` in `ef prepare`.** Install the research extra: `pip install -e ".[research]"`.

## MIG (Multi-Instance GPU)

**All ranks land on the same MIG slice, or `torch.cuda.device_count()` is 1 on every rank.** A CUDA process can use
only one MIG instance. When a job is given several slices, `CUDA_VISIBLE_DEVICES` holds a comma-separated list of MIG
UUIDs (`MIG-...`). Give each rank exactly one UUID and use device 0 inside the process:

```bash
IFS=, read -ra D <<< "$CUDA_VISIBLE_DEVICES"
export CUDA_VISIBLE_DEVICES="${D[$LOCAL_RANK]}" LOCAL_RANK=0
```

`slurm/run.sbatch` does this per `srun` task. With `torchrun`, wrap the worker in a small script that does the same.

**NCCL error about duplicate GPUs or "same device" when ranks use slices of one card.** Slices of one physical GPU
share a PCI bus ID, which NCCL rejects by default. Set `NCCL_MULTI_RANK_GPU_ENABLE=1` (the runner sets it automatically
when `CUDA_VISIBLE_DEVICES` starts with `MIG-`).

**All-to-all is slow on MIG.** Slices have no peer-to-peer path, so NCCL moves data through host shared memory. This is
a property of the hardware configuration; see [hardware](hardware.md) and [limitations](limitations.md).

**Energy is reported as unavailable.** NVML reports power per physical card, which cannot be split between MIG
slices. This is expected.

## Distributed runs

**Ranks hang and the job ends with an NCCL watchdog timeout.** Every rank must issue the same collectives in the same
order. In ExpertFlow, ranks with no work still run empty MoE steps so collectives stay matched. A hang usually means one
rank left a loop early (an example and its fix are in `docs/FAILURES.md`, "Quality: lockstep drain"). To debug:

- set `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` so a failure on one rank stops all ranks;
- shorten the timeout with `EF_NCCL_TIMEOUT_MIN=5` while debugging (default 20 minutes);
- set `NCCL_DEBUG=WARN` (or `INFO` for one short run) and `EF_DEBUG_SYNC=1` to localize the failing layer.

**`Address already in use` when starting tests or jobs.** The tests use fixed localhost ports between 29500 and 29600.
Under Slurm, `run.sbatch` derives `MASTER_PORT` from the job ID. Pick a free port for manual runs.

**gloo hangs on macOS with several ranks.** A hang inside a matched gloo collective was seen on macOS and could not be
reproduced on Linux. Run the multi-rank CPU tests on Linux when possible.

**Wrong GPU count on a shared node.** `nvidia-smi` lists every GPU on the node, not only the ones allocated to your job.
Count allocated GPUs from `SLURM_GPUS_ON_NODE` or `CUDA_VISIBLE_DEVICES`.

## Models

**`ValueError ... requires accelerate` (or `device_map` errors) when building the stock reference model.** Loading a
Transformers model with `device_map` needs the `accelerate` package. ExpertFlow's own loader does not need it. The
equivalence check builds the stock reference without `device_map` (on CPU in bf16 when the model does not fit on one
device), so install `accelerate` only if you add code that uses `device_map`.

**`KeyError: missing checkpoint tensor for ...`.** The checkpoint does not use a supported per-expert key layout
(see [models](models.md)). Fused or quantized expert layouts are not supported.

**Out of memory on load.** Every rank holds all non-expert weights plus its expert slots and replicas. Use more ranks,
fewer replica slots (`extra_slots`), or a smaller batch. See the memory table in [models](models.md).

**Weights download on every job.** Stage the pinned snapshot once to node-local disk (`python -m expertflow.stage`)
and set `HF_HUB_OFFLINE=1` for the run, as `slurm/run.sbatch` does.

## Scheduler limits

Cluster schedulers often cap a single job's GPU time (for example a fixed number of GPU-minutes per job, so 8 GPUs get
half the wall time of 4 GPUs), the number of queued jobs per user, and the maximum wall time per partition. A long job
that exceeds a per-job cap may stay pending forever without an obvious error. ExpertFlow's campaign tool
(`expertflow/campaign.py`) splits a plan into short shards that each fit under such caps and resumes unfinished blocks.
Check your cluster's limits (for Slurm: `sacctmgr show qos`, `scontrol show partition`) and adjust shard sizes and
the `#SBATCH` account and QOS lines in `slurm/`.

The runner stops starting new blocks when the remaining allocation time is shorter than a block's estimate, and stops
serving at the next step after the scheduler's warning signal (`--signal=B:USR1@900` in `run.sbatch`). Unfinished
blocks are picked up by `ef resume`.

## Results and reports

**`gate.json` shows `ValueError: Flags must be 0 or 1`.** Older snapshots were produced before a reporting fix
(see `docs/FAILURES.md`). Re-run `ef summarize` with the current code.

**Results say `pending` or `incomplete`.** The sealed evaluation is not finished, or some pairs were excluded (the
reasons are listed in the file). Incomplete evaluations are never truncated into a smaller balanced set for the
primary comparison.
