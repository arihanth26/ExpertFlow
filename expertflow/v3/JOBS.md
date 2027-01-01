# V3 fixedcap GPU jobs

Development data only. Nothing here reads or writes V1 or V2 run directories; use a new run directory.
All model jobs go through `slurm/run.sbatch` and `expertflow.runner` and are resumable at block granularity.
Keep every job of one comparison on one hardware type (run.sbatch pins pending peers listed in
`<run>/pin_peers`).

Placeholders: `$V` is the project root on the cluster (the directory holding `releases/`, `plans/`, `runs/`,
`data/`), `$REL` a code release directory name, `$BAD` a node to exclude.

## 1. Smoke (no model weights, one job, 45 min)

```bash
sbatch -p ice-bw-gpu --constraint=RTX-Pro-Blackwell --exclude=$BAD \
  --export=ALL,EF3_CODE=$V/releases/$REL,EF3_OUT=$V/runs/v3-fc-smoke slurm/v3/fc-gpu-smoke.sbatch
```

Output: `runs/v3-fc-smoke/fc_gpu-<job>.json` (equivalence, CUDA graph check, one-layer microbenchmark) and
`batch-<job>.log`. Use its microbenchmark to choose `--compute` for the plans below.

## 2. Plans

Generate in a CPU job (no compute on login nodes):

```bash
srun -p ice-cpu -A coc -q coc-ice -t 10 -c 2 --mem=4G \
  env PYTHONPATH=$V/releases/$REL ~/venv-vllm/bin/python -m expertflow.v3.plans_fc write --out-dir $V/plans/v3fc --compute dense
```

This writes `qwen-v3fc-{1..4}.json` and `jobs.json`. Job 1: calibration (counts, capacity), equivalence
(teacher-forced logits with the batch-composition noise floor, greedy generation), decode phase profile.
Jobs 2 to 4: matched timed sets (natural, skew-moderate, burst at 80 % capacity, rank-hot; seeds 41 to 43;
arms v1-primary, v2-primary-auto, fc-primary, fc-lookup, fc-whole_uniform).

## 3. Model jobs (8 GPUs or 8 MIG slices, 60 min each)

```bash
COMMON="ALL,EF_ROOT=$V,EF_RUN=v3-fc-bw,EF_RELEASE=$REL,EF_REPO=Qwen/Qwen3-30B-A3B-Instruct-2507,EF_REVISION=0d7cf23991f4"
SUB=(--account=coc --qos=coc-ice -p ice-bw-gpu --constraint=RTX-Pro-Blackwell --exclude=$BAD --gres=gpu:8 --ntasks=1
     --cpus-per-task=56 --mem=480G --signal=B:USR1@300 -t 01:00:00)
J1=$(sbatch --parsable -J ef3-fc1 "${SUB[@]}" --export="$COMMON,EF_PLAN=v3fc/qwen-v3fc-1.json" $V/releases/$REL/slurm/run.sbatch)
for i in 2 3 4; do
  sbatch --parsable -J ef3-fc$i "${SUB[@]}" --dependency=afterok:$J1 --export="$COMMON,EF_PLAN=v3fc/qwen-v3fc-$i.json" \
    $V/releases/$REL/slurm/run.sbatch
done
```

For full GPUs replace the partition flags with `-p ice-gpu --constraint=HX00` and use a separate run
directory (for example `v3-fc-hx00`).

Expected work (priors, `est_s` in the plans): job 1 about 26 min of blocks, jobs 2 to 4 about 29 min each, plus
5 to 10 min of weight staging per job.

## Reading the results

* `blocks/v3fc-equiv.json`: `agreement[arm]` against v1-primary and `agreement["v1-primary-batch1"]`, the noise
  floor of the unchanged path; `generation[arm]` exact greedy sequences.
* `blocks/v3fc-profile.json`: per arm and batch bucket, GPU and host phase times and
  `explicit_syncs_per_call` (expected 1 for the default path, 0 for fixedcap during decode).
* `blocks/v3fc-set-*.json`: per arm `elapsed_s` (fixed work), token latencies, MoE imbalance. Compare
  arms within a block (same workload hash), then across seeds.
