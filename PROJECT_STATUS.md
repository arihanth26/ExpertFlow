# ExpertFlow project status

Updated 2026-12-31 10:30 US Eastern (21:00 India).

## Where things stand

| Area | State |
|---|---|
| Engine, dispatch, placement, controller, runner, CLI | Built. Local unit, distributed (gloo) and model-equivalence tests pass. |
| Full pipeline smoke on the cluster software stack | Passed on PACE ice-cpu (job 8135465, torch 2.14, 2 ranks, every block type). |
| GPU experiments | Qwen equivalence, calibration and development complete; Mixtral complete; Qwen sealed evaluation in progress. |
| Results, gate, freeze | Freeze done: nothing qualified, policy static; diagnostic challenger round robin. Interim summaries in results/summary. |
| Site, README, docs | Not started beyond the plan. |

## Hardware actually used

RTX PRO 6000 Blackwell Server Edition nodes in ice-bw-gpu. Each node has 8 physical 96 GB cards, each split into two
MIG 2g.48gb slices; a job's "GPU" is one slice (half a card, 48 GB, isolated memory and compute). Ranks on slices of the
same physical card need NCCL_MULTI_RANK_GPU_ENABLE=1. No peer-to-peer between slices. Per-run energy is not attributable
on MIG and is reported as unavailable. H100 and H200 had no capacity that could start soon.

## Scheduler constraint that shaped the plan

QOS coc-ice caps each job at 960 GPU-minutes (8 GPUs for 2 hours, 4 GPUs for 4 hours). The plan is split into
short parallel shards (`expertflow/campaign.py`). Qwen: 22 jobs in 5 waves (equivalence and calibration, then
development D, then development M/A/J with Stage D selection, then freeze and sealed evaluation). Mixtral: 6 jobs.
The first job of a model to start pins every pending sibling to the same partition and GPU type.

## Incidents

- Local macOS gloo hang (both ranks inside the same matched collective): not reproduced on Linux; GPU runs use NCCL.
- Submitted 16-hour jobs could never start (QOS cap): cancelled, replanned as shards.
- run.sbatch counted all GPUs on a shared node: fixed to SLURM_GPUS_ON_NODE.
- MIG: one slice per rank, NCCL multi-rank flag, CPU bf16 stock reference when the model exceeds one slice.
- Uncorrectable ECC error on one Blackwell node (one card): node excluded for every job.

## Commands

- Status: `python -m expertflow.cli status` (writes ops/STATUS-JOBS.md)
- Resume unfinished blocks: `python -m expertflow.cli resume`
- Collect and summarize: `python -m expertflow.cli collect && python -m expertflow.cli summarize`
