# ExpertFlow V2 GPU job requests

All jobs use development data only (calibration split for counts and capacity, development split for
everything else). Nothing here reads or writes V1 run directories or the sealed test split.
Every model job runs through `slurm/run.sbatch` and `expertflow.runner`, so it is resumable at block
granularity: resubmitting the same plan into the same run directory skips blocks whose result file
carries a matching block hash. A0 is resumable per step (`<out>/<step>.done`).

Hardware: 8 full GPUs, constraint `HX00` (H100 or H200, whichever starts first). Keep all jobs of one
wave on the same GPU type (run.sbatch pins pending peers listed in `EF_PIN_PEERS` / `<run>/pin_peers`).
Blackwell MIG comparisons come later with the same plans (separate run directory).

## One-time setup (login node)

```bash
V2=~/scratch/expertflow-v2
# data: read-only link to the prepared prompts (prompts.jsonl with calibration/development/test splits)
[ -e $V2/data ] || ln -s ~/scratch/expertflow/data $V2/data
# immutable code release from branch v2-dispatch (commit recorded in the name)
REL=v2-dispatch-$(git -C <worktree> rev-parse --short HEAD)
mkdir -p $V2/releases/$REL && rsync -a --exclude __pycache__ <worktree>/expertflow <worktree>/tests $V2/releases/$REL/
# plans (already generated and committed under plans/v2/; regenerate with the command below if code changed)
mkdir -p $V2/plans/v2 && rsync -a <worktree>/plans/v2/ $V2/plans/v2/
#   PYTHONPATH=$V2/releases/$REL ~/venv-vllm/bin/python -m expertflow.v2.plans_v2 write --out-dir $V2/plans/v2
```

Common model-job exports (Qwen3-30B-A3B, pinned revision as in V1):

```bash
COMMON="ALL,EF_ROOT=$V2,EF_RUN=v2-qwen-hx00,EF_RELEASE=$REL,EF_REPO=Qwen/Qwen3-30B-A3B-Instruct-2507,EF_REVISION=0d7cf23991f4"
SB="sbatch -p ice-gpu --constraint=HX00 --gres=gpu:8 --cpus-per-task=... (as V1) "
```

All model jobs share one run directory (`runs/v2-qwen-hx00`), because B blocks need A1's
`calib/counts.npy`, `calib/capacity.json` and `calib/cost_v2.json`.

## Jobs

| job | what | GPUs | walltime | GPU-min | expected work (prior) | depends on | outputs |
|---|---|---|---|---|---|---|---|
| A0 | Triton kernel selftest (exact), GPU pytest subset, topology static + NCCL, microbench (8 GPUs in parallel) | 8 | 40 min | 320 | 20 to 30 min, no weights | none | `$V2/runs/v2-a0-hx00/*.json` |
| A1 | `qwen-v2-A1.json`: v2a-calib (7 min), v2a-equiv (10 min), v2a-profile-decode + cost fit (13 min) | 8 | 60 min | 480 | 30 min blocks + 5 to 10 min staging | none (A0 not required) | `runs/v2-qwen-hx00/blocks/v2a-*.json`, `calib/cost_v2.json` |
| A2 | `qwen-v2-A2.json`: v2a-profile-prefill (9 min), v2a-kernels (8 min) | 8 | 45 min | 360 | 17 min + staging | afterany:A1 | blocks `v2a-profile-prefill`, `v2a-kernels` |
| B-screen-1..5 | `qwen-v2-B-screen-{1..5}.json`: 10 scenarios x 11 arms, seed 11, budget 16 (2 blocks/job, 15 min each) | 8 | 60 min each | 480 each | 29.5 min + staging | afterok:A1 | blocks `v2b-screen-*` |
| B-sweep-1..5 | batch 4/64, prefill-heavy, short prompts/long outputs, rates cap50/cap100 (7 arms) | 8 | 60 min each | 480 each | 19.5 to 28 min + staging | afterok:A1 | blocks `v2b-batch*`, `v2b-prefill-*`, `v2b-shortprompt-*`, `v2b-rate-*` |
| B-budget-1..4 | budgets 0, 8, 32, 64 (one budget per job, natural + skew-severe, 6 arms, one reload) | 8 | 50 min each | 400 each | 21 min + staging | afterok:A1 | blocks `v2b-budget*` |
| B-expand | generated after B-screen: `python -m expertflow.v2.plans_v2 expand --run-dir $V2/runs/v2-qwen-hx00 --out $V2/plans/v2/qwen-v2-B-expand.json`; two more seeds only for scenarios where any V2 arm moved fixed-work time by more than 3 percent vs v1-primary | 8 | per shard | | depends on screen | afterok:all B-screen | blocks `v2b-expand-*` |

Priority if GPU time is short: A0, A1, B-screen-1..5, A2, B-budget, B-sweep, B-expand.
Total requested: A0 320 + A1 480 + A2 360 + screen 2400 + sweep 2400 + budget 1600 = about 7560 GPU-minutes.
Per-block expected minutes are in each plan (`est_s`, priors); the runner refuses to start a block
when `est_s * 1.5 + 300 s` exceeds the remaining allocation, and stops cleanly on SIGUSR1.

### A0 command

```bash
OUT=$V2/runs/v2-a0-hx00
sbatch -p ice-gpu --constraint=HX00 --gres=gpu:8 -t 00:40:00 --cpus-per-task=32 \
  --export=ALL,EF2_CODE=$V2/releases/$REL,EF2_OUT=$OUT $V2/releases/$REL/expertflow/v2/jobs/v2-a0.sbatch
```

Outputs: `selftest_triton.json` (must show `n_fail: 0`), `selftest_torch_gpu.json`, `pytest_gpu.log`,
`topo_static.json`, `topo_nccl.json` (includes NCCL transport summary; raw NCCL logs are deleted),
`microbench.json` (rows: policy x backend x budget x tokens; decide and decide+pack ms, kernels, syncs;
plus host table refresh ms for 48 layers).

### Model jobs

```bash
A1=$(sbatch --parsable -p ice-gpu --constraint=HX00 --gres=gpu:8 -t 01:00:00 --export=$COMMON,EF_PLAN=v2/qwen-v2-A1.json $V2/slurm/run.sbatch)
A2=$(sbatch --parsable --dependency=afterany:$A1 ... -t 00:45:00 --export=$COMMON,EF_PLAN=v2/qwen-v2-A2.json $V2/slurm/run.sbatch)
for i in 1 2 3 4 5; do sbatch --dependency=afterok:$A1 ... -t 01:00:00 --export=$COMMON,EF_PLAN=v2/qwen-v2-B-screen-$i.json $V2/slurm/run.sbatch; done
for i in 1 2 3 4 5; do sbatch --dependency=afterok:$A1 ... -t 01:00:00 --export=$COMMON,EF_PLAN=v2/qwen-v2-B-sweep-$i.json $V2/slurm/run.sbatch; done
for i in 1 2 3 4; do sbatch --dependency=afterok:$A1 ... -t 00:50:00 --export=$COMMON,EF_PLAN=v2/qwen-v2-B-budget-$i.json $V2/slurm/run.sbatch; done
```

`slurm/run.sbatch` is the V1 script (copied into `$V2/slurm/`); it needs `$EF_ROOT/plans/$EF_PLAN`,
`$EF_ROOT/releases/$EF_RELEASE`, `$EF_ROOT/data/prepared`, stages weights to node-local disk with
`expertflow.stage`, and writes `runs/$EF_RUN/blocks/<id>.json`.

## Checks before trusting timed results

1. A0 `selftest_triton.json`: `n_fail == 0` (Triton kernels equal the NumPy reference exactly).
2. A1 `v2a-equiv`: every V2 arm's logits agreement with the V1 EP primary path is at the level of the
   `v1-primary-batch1` noise floor (KL, top-1 agreement outside near ties). If not, do not use B results
   for that arm.
3. `v2a-profile-decode` produced `calib/cost_v2.json` with `measured: true` (B arms with `cost: "calib"`
   fall back to the documented priors otherwise; each arm records the cost it used in `v2_state.cfg`).

## V2-C (prepared, not queued): freeze and held-out evaluation

Pre-registered rule and decision criteria: `expertflow/v2/PREREGISTRATION.md`. Steps (login node, after
all B-screen blocks and A1's `v2a-equiv` exist; optional B-expand first):

```bash
PY="PYTHONPATH=$V2/releases/$REL ~/venv-vllm/bin/python"
$PY -m expertflow.v2.plans_v2c freeze --dev-run $V2/runs/v2-qwen-hx00 --out $V2/runs/v2-qwen-hx00/frozen_v2.draft.json
$PY -m expertflow.v2.fresh_data --prepared $V2/data/prepared --out $V2/data/v2c --raw $V2/data/raw-v2c   # CPU, downloads ~200 MB
$PY -m expertflow.v2.plans_v2c finalize --draft $V2/runs/v2-qwen-hx00/frozen_v2.draft.json --fresh $V2/data/v2c \
    --c-run $V2/runs/v2c-qwen-hx00 --plans $V2/plans/v2c
```

`$V2/data` is a symlink to V1 data: create `$V2/data` as a real directory holding a `prepared` symlink
plus the new `v2c` directory instead, so nothing is written into V1's tree. C jobs: run.sbatch with
`EF_RUN=v2c-qwen-hx00`, `EF_PLAN=v2c/qwen-v2-C-<i>.json`, same GPU type as B; 27 blocks (calib, equiv,
20 fixed-work sets, 5 open-loop sets), about 4 jobs of 55 to 60 minutes; C-1 first (calibration on the
held-out calib split), the rest afterok C-1. Analysis: `plans_v2c analyze --c-run $V2/runs/v2c-qwen-hx00`.
