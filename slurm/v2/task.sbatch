#!/bin/bash
# ExpertFlow V2 generic task: runs one Python module from an immutable V2 release, either once (EF2_TASKS=1)
# or once per allocated GPU (EF2_TASKS=gpu, torch.distributed env set per rank). Resource flags come from sbatch.
# Inputs (exported): EF2_ROOT, EF2_RELEASE, EF2_RUN, EF2_MODULE, EF2_ARGS (JSON list file; placeholders
# {MODEL} {RUN} {DATA} {DEADLINE} {LOCAL} are substituted), optional EF2_REPO/EF2_REVISION (stage weights), EF2_TASKS.
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --signal=B:USR1@300
#SBATCH --output=%x-%j.out
set -uo pipefail
: "${EF2_ROOT:?}" "${EF2_RELEASE:?}" "${EF2_RUN:?}" "${EF2_MODULE:?}" "${EF2_ARGS:?}"
RUN="$EF2_ROOT/runs/$EF2_RUN"
mkdir -p "$RUN/logs"
exec >>"$RUN/logs/job-$SLURM_JOB_ID.log" 2>&1
echo "== start $(date -Is) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION module=$EF2_MODULE"
PY="$HOME/venv-vllm/bin/python"
# rendezvous port: ask the OS for a free one (a fixed job-id port collided on a shared node, job 8156458)
export EF_MASTER_PORT="${EF_MASTER_PORT:-$("$PY" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}"
LOCAL="${TMPDIR:-/tmp/ef2-$SLURM_JOB_ID}/ef2"
mkdir -p "$LOCAL"
# compile caches on node-local disk (the home quota may be full; a full home broke Triton compiles once)
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOCAL/cache}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$LOCAL/cache/triton}" \
       TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$LOCAL/cache/inductor}" TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$LOCAL/cache/torch_ext}"
trap 'rm -rf "$LOCAL/model"' EXIT
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(date -d "$END" +%s)
NGPU="${SLURM_GPUS_ON_NODE:-0}"
FEATURE=$(scontrol show node "$(hostname -s)" 2>/dev/null | grep -o 'AvailableFeatures=[^ ]*' | tr ',' '\n' \
  | grep -E '^(H100|H200|RTX-Pro-Blackwell|A100-80GB|A100-40GB|L40S|A40|cpu-gnr|cpu-amd|cpu-large|cpu-small)$' | head -1)
GPUNAME=""
if [ "$NGPU" -gt 0 ] 2>/dev/null; then
  GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
  nvidia-smi topo -m > "$RUN/logs/topo-$SLURM_JOB_ID.txt" 2>&1
  { nvidia-smi -L; nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,mig.mode.current --format=csv; } > "$RUN/logs/nvsmi-$SLURM_JOB_ID.txt" 2>&1
fi
printf '{"job": "%s", "partition": "%s", "feature": "%s", "gpu": "%s", "ngpu": %s, "cpus": %s, "start": "%s", "end": "%s"}\n' \
  "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$FEATURE" "$GPUNAME" "$NGPU" "${SLURM_CPUS_ON_NODE:-0}" "$(date -Is)" "$END" > "$RUN/alloc-$SLURM_JOB_ID.json"
cp -r "$EF2_ROOT/releases/$EF2_RELEASE" "$LOCAL/code"
MODEL=""
if [ -n "${EF2_REPO:-}" ]; then
  T0=$(date +%s)
  PYTHONPATH="$LOCAL/code" HF_HUB_DISABLE_TELEMETRY=1 "$PY" -m expertflow.stage --repo "$EF2_REPO" --revision "$EF2_REVISION" \
    --dest "$LOCAL/model" --report "$RUN/stage-$SLURM_JOB_ID.json" || { echo "staging failed"; exit 3; }
  MODEL=$(cat "$LOCAL/model/PATH")
  echo "staged in $(( $(date +%s) - T0 )) s"
fi
mapfile -t ARGS < <("$PY" -I -c 'import json,sys
sub = dict(zip(["{MODEL}", "{RUN}", "{DATA}", "{DEADLINE}", "{LOCAL}"], sys.argv[2:7]))
for a in json.load(open(sys.argv[1])):
    a = str(a)
    for k, v in sub.items():
        a = a.replace(k, v)
    print(a)' "$EF2_ARGS" "$MODEL" "$RUN" "$EF2_ROOT/data" "$DEADLINE" "$LOCAL")
export PYTHONPATH="$LOCAL/code:$EF2_ROOT/pylib" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_MULTI_RANK_GPU_ENABLE=1 EF_NCCL_TIMEOUT_MIN=20
STOPFILE="$RUN/logs/usr1-$SLURM_JOB_ID"
trap 'echo "USR1 at $(date -Is)" >> "$STOPFILE"; [ -n "${STEP_PID:-}" ] && kill -USR1 "$STEP_PID" 2>/dev/null' USR1
if [ "${EF2_TASKS:-1}" = "gpu" ] && [ "$NGPU" -gt 0 ]; then
  export OMP_NUM_THREADS=$(( SLURM_CPUS_ON_NODE / NGPU ))
  srun --ntasks="$NGPU" --ntasks-per-node="$NGPU" --cpus-per-task=$(( SLURM_CPUS_ON_NODE / NGPU )) --kill-on-bad-exit=1 \
    bash -c 'IFS=, read -ra D <<< "${CUDA_VISIBLE_DEVICES:-}"; if [[ "${D[0]:-}" == MIG-* ]]; then export CUDA_VISIBLE_DEVICES="${D[$SLURM_LOCALID]}" LOCAL_RANK=0; else export LOCAL_RANK=$SLURM_LOCALID; fi; export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_WORLD_SIZE=$SLURM_NTASKS MASTER_ADDR=$(hostname) MASTER_PORT=$EF_MASTER_PORT; exec "$0" "$@"' \
    "$PY" -m "$EF2_MODULE" "${ARGS[@]}" &
else
  export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}" MASTER_ADDR=127.0.0.1 MASTER_PORT=$EF_MASTER_PORT
  "$PY" -m "$EF2_MODULE" "${ARGS[@]}" &
fi
STEP_PID=$!
wait $STEP_PID; RC=$?
while kill -0 $STEP_PID 2>/dev/null; do wait $STEP_PID; RC=$?; done
echo "== end $(date -Is) rc=$RC"
printf '{"job": "%s", "rc": %s, "end": "%s"}\n' "$SLURM_JOB_ID" "$RC" "$(date -Is)" > "$RUN/exit-$SLURM_JOB_ID.json"
exit $RC
