#!/bin/bash
# ExpertFlow packed run: one node, one process per GPU, plan blocks executed in priority order.
# Submitted by `ef submit`; all parameters arrive through --export variables (no shell interpolation
# of untrusted text). Resource flags (partition, gres, time, constraint, dependency) come from the CLI.
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --signal=B:USR1@900
#SBATCH --output=%x-%j.out
set -uo pipefail
: "${EF_ROOT:?}" "${EF_RUN:?}" "${EF_PLAN:?}" "${EF_RELEASE:?}" "${EF_REPO:?}" "${EF_REVISION:?}"
RUN="$EF_ROOT/runs/$EF_RUN"
mkdir -p "$RUN/logs"
exec >>"$RUN/logs/batch-$SLURM_JOB_ID.log" 2>&1
echo "== start $(date -Is) job=$SLURM_JOB_ID node=$(hostname) partition=$SLURM_JOB_PARTITION"
PY="$HOME/venv-vllm/bin/python"
# rendezvous port: ask the OS for a free one (a fixed job-id port collided on a shared node, job 8156458)
export EF_MASTER_PORT="${EF_MASTER_PORT:-$("$PY" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}"
LOCAL="${TMPDIR:-/scratch/$SLURM_JOB_ID}/ef"
mkdir -p "$LOCAL"
# compile caches on node-local disk (the home quota may be full; a full home broke Triton compiles once)
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOCAL/cache}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$LOCAL/cache/triton}" \
       TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$LOCAL/cache/inductor}" TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$LOCAL/cache/torch_ext}"
# GPUs allocated to this job (nvidia-smi lists every GPU on a shared node, so it cannot be used to count)
NGPU="${SLURM_GPUS_ON_NODE:-$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .)}"
[ "$NGPU" -ge 1 ] 2>/dev/null || { echo "cannot determine allocated GPUs"; exit 4; }
echo "allocated GPUs: $NGPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
FEATURE=$(scontrol show node "$(hostname -s)" 2>/dev/null | grep -o 'AvailableFeatures=[^ ]*' | tr ',' '\n' | grep -E '^(H100|H200|RTX-Pro-Blackwell|A100-80GB|L40S)$' | head -1)
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(date -d "$END" +%s)
{ echo "{\"job\": \"$SLURM_JOB_ID\", \"node\": \"$(hostname)\", \"partition\": \"$SLURM_JOB_PARTITION\", \"gpu\": \"$GPUNAME\", \"ngpu\": $NGPU, \"feature\": \"$FEATURE\", \"end\": \"$END\", \"deadline\": $DEADLINE, \"start\": \"$(date -Is)\"}"; } > "$RUN/alloc-$SLURM_JOB_ID.json"
scontrol show job "$SLURM_JOB_ID" > "$RUN/logs/scontrol-$SLURM_JOB_ID.txt"
nvidia-smi topo -m > "$RUN/logs/topo-$SLURM_JOB_ID.txt" 2>&1
{ nvidia-smi -L; nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,mig.mode.current --format=csv; nvidia-smi -q; } > "$RUN/logs/nvsmi-$SLURM_JOB_ID.txt" 2>&1
# Pin pending peer jobs (continuations) to this GPU type so comparisons stay on identical hardware.
PEERS="${EF_PIN_PEERS:-}$( [ -f "$RUN/pin_peers" ] && tr -d ' \n' < "$RUN/pin_peers")"
if [ -n "$PEERS" ] && [ -n "$FEATURE" ]; then
  for J in $(echo "$PEERS" | tr ',' ' '); do
    if [ "$(squeue -h -j "$J" -o %T 2>/dev/null)" = "PENDING" ]; then
      scontrol update JobId="$J" Partition="$SLURM_JOB_PARTITION" Features="$FEATURE" && echo "pinned $J to $SLURM_JOB_PARTITION/$FEATURE"
    fi
  done
fi
STOPFILE="$RUN/logs/usr1-$SLURM_JOB_ID"
trap 'echo "USR1 at $(date -Is)" >> "$STOPFILE"; [ -n "${STEP_PID:-}" ] && kill -USR1 "$STEP_PID" 2>/dev/null' USR1
# Immutable code release copied to node-local disk
cp -r "$EF_ROOT/releases/$EF_RELEASE" "$LOCAL/code"
echo "release $EF_RELEASE"
# Stage weights (node-local, verified)
T0=$(date +%s)
PYTHONPATH="$LOCAL/code" HF_HUB_DISABLE_TELEMETRY=1 "$PY" -m expertflow.stage --repo "$EF_REPO" --revision "$EF_REVISION" \
  --dest "$LOCAL/model" --report "$RUN/stage-$SLURM_JOB_ID.json" || { echo "staging failed"; exit 3; }
MODEL=$(cat "$LOCAL/model/PATH")
echo "staged in $(( $(date +%s) - T0 )) s -> $MODEL"
export PYTHONPATH="$LOCAL/code" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
       NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_MULTI_RANK_GPU_ENABLE=1
srun --ntasks="$NGPU" --ntasks-per-node="$NGPU" --cpus-per-task=$(( SLURM_CPUS_ON_NODE / NGPU )) --kill-on-bad-exit=1 \
  bash -c 'IFS=, read -ra D <<< "${CUDA_VISIBLE_DEVICES:-}"; if [[ "${D[0]:-}" == MIG-* ]]; then export CUDA_VISIBLE_DEVICES="${D[$SLURM_LOCALID]}" LOCAL_RANK=0; else export LOCAL_RANK=$SLURM_LOCALID; fi; export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS MASTER_ADDR=$(hostname) MASTER_PORT=$EF_MASTER_PORT; exec "$0" -m expertflow.runner "$@"' \
  "$PY" --plan "$EF_ROOT/plans/$EF_PLAN" --run-dir "$RUN" --model-path "$MODEL" --data-dir "$EF_ROOT/data/prepared" --deadline "$DEADLINE" &
STEP_PID=$!
wait $STEP_PID; RC=$?
# a trapped signal interrupts wait; wait again for the step to flush and exit
while kill -0 $STEP_PID 2>/dev/null; do wait $STEP_PID; RC=$?; done
echo "== end $(date -Is) rc=$RC"
echo "{\"job\": \"$SLURM_JOB_ID\", \"rc\": $RC, \"end\": \"$(date -Is)\"}" > "$RUN/exit-$SLURM_JOB_ID.json"
exit $RC
