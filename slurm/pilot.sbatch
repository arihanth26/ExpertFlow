#!/bin/bash
#SBATCH --job-name=ef-pilot
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=00:50:00
#SBATCH --signal=B:USR1@240
#SBATCH --output=%x-%j.out
# Wave 1 pilot. Weights are staged to node-local disk only and deleted by the node epilog.
set -euo pipefail
EF_ROOT=${EF_ROOT:?set EF_ROOT}
RUN=$EF_ROOT/runs/pilot-$SLURM_JOB_ID
mkdir -p "$RUN"
STAGE=${TMPDIR:-/scratch/$SLURM_JOB_ID}/ef-stage
mkdir -p "$STAGE"
PY=$HOME/venv-vllm/bin/python
export PYTHONPATH=$EF_ROOT/code PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$STAGE/hf
trap 'echo "batch shell got USR1 at $(date -Is)" >> "$RUN/signals.txt"' USR1
{ date -Is; hostname; echo "TMPDIR=${TMPDIR:-unset}"; df -h "$STAGE"; scontrol show job "$SLURM_JOB_ID" | grep -E "TimeLimit|EndTime|TRES"; } > "$RUN/env.txt"
# NCCL probe and step-signal propagation test (scancel sends USR1 to steps after 20 s)
srun --ntasks=2 --kill-on-bad-exit=1 bash -c 'RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS MASTER_ADDR=$(hostname) MASTER_PORT=29511 '"$PY"' -m expertflow.nccl_probe --out '"$RUN"' --wait-signal 60' &
PROBE=$!
sleep 25; scancel --signal=USR1 "$SLURM_JOB_ID" || true
wait $PROBE || echo "probe failed rc=$?" >> "$RUN/errors.txt"
srun --ntasks=1 "$PY" -m expertflow.pilot --out "$RUN" --stage "$STAGE" &
wait $! || echo "pilot failed rc=$?" >> "$RUN/errors.txt"
echo done > "$RUN/DONE"
