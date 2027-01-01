#!/bin/bash
#SBATCH -J ef2-diag-p2
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-gpu,ice-bw-gpu
#SBATCH --constraint=RTX-Pro-Blackwell|H100|H200
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=448G
#SBATCH -t 00:55:00
#SBATCH --signal=B:USR1@120
#SBATCH -o %x-%j.out
# Numerical-correctness Phase 2 (docs/correctness.md): expert-parallel Qwen3-30B-A3B in float32 and bfloat16,
# policies primary and round_robin (16 extra replica slots, V1 uniform placement), compared layer by layer
# with the Phase 1 references; then the predeclared verdict. One process per GPU or MIG slice; same
# launch conventions as slurm/run.sbatch (one MIG UUID per rank, NCCL_MULTI_RANK_GPU_ENABLE=1, port from job id).
# Resource flags match the V1 equivalence shard; to reproduce the exact V1 hardware use
#   sbatch -p ice-bw-gpu --constraint=RTX-Pro-Blackwell ...
#
# usage (after Phase 1 succeeded):
#   sbatch --dependency=afterok:<phase1 job> --export=ALL,EF2_ROOT=<v2 root>,EF2_CODE=<code snapshot>,EF2_RUN=<run name> \
#          slurm/v2/diag-phase2-gpu.sbatch
# optional: EF2_VARIANTS (comma list, default all six), EF_REPO, EF_REVISION.
# output: $EF2_ROOT/runs/$EF2_RUN/phase2/{phase2.json, verdict.json, logs}
set -uo pipefail
: "${EF2_ROOT:?}" "${EF2_CODE:?}" "${EF2_RUN:?}"
REPO="${EF_REPO:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
REV="${EF_REVISION:-0d7cf23991f4}"
RUN="$EF2_ROOT/runs/$EF2_RUN"
REF="$RUN/phase1"
OUT="$RUN/phase2"
mkdir -p "$OUT"
exec >>"$OUT/batch-$SLURM_JOB_ID.log" 2>&1
echo "== start $(date -Is) job=$SLURM_JOB_ID node=$(hostname) partition=$SLURM_JOB_PARTITION"
[ -f "$REF/phase1.json" ] && [ -f "$REF/inputs.pt" ] && [ -f "$REF/ref/T32/h_in.pt" ] || { echo "Phase 1 output missing in $REF"; exit 2; }
NGPU="${SLURM_GPUS_ON_NODE:-$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .)}"
[ "$NGPU" -ge 1 ] 2>/dev/null || { echo "cannot determine allocated GPUs"; exit 4; }
echo "allocated GPUs: $NGPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
{ nvidia-smi -L; nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,mig.mode.current --format=csv; } > "$OUT/nvsmi-$SLURM_JOB_ID.txt" 2>&1
scontrol show job "$SLURM_JOB_ID" > "$OUT/scontrol-$SLURM_JOB_ID.txt" 2>&1
lscpu > "$OUT/lscpu-$SLURM_JOB_ID.txt" 2>&1
PY="$HOME/venv-vllm/bin/python"
# rendezvous port: ask the OS for a free one (a fixed job-id port collided on a shared node, job 8156458)
export EF_MASTER_PORT="${EF_MASTER_PORT:-$("$PY" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}"
LOCAL="${TMPDIR:-/scratch/$SLURM_JOB_ID}/ef2-diag"
mkdir -p "$LOCAL"
# compile caches on node-local disk (the home quota may be full; a full home broke Triton compiles once)
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOCAL/cache}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$LOCAL/cache/triton}" \
       TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$LOCAL/cache/inductor}" TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$LOCAL/cache/torch_ext}"
cp -r "$EF2_CODE" "$LOCAL/code" || { echo "cannot copy code snapshot $EF2_CODE"; exit 2; }
T0=$(date +%s)
PYTHONPATH="$LOCAL/code" HF_HUB_DISABLE_TELEMETRY=1 "$PY" -m expertflow.stage --repo "$REPO" --revision "$REV" \
  --dest "$LOCAL/model" --report "$OUT/stage-$SLURM_JOB_ID.json" || { echo "staging failed"; exit 3; }
MODEL=$(cat "$LOCAL/model/PATH")
echo "staged in $(( $(date +%s) - T0 )) s -> $MODEL"
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(( $(date -d "$END" +%s) - 240 ))
VARIANTS="${EF2_VARIANTS:-ep-fp32-primary,ep-fp32-round_robin,ep-bf16-primary,ep-bf16strict-primary,ep-bf16-primary-batch1,ep-bf16-round_robin}"
export PYTHONPATH="$LOCAL/code:$EF2_ROOT/pylib" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
       NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_MULTI_RANK_GPU_ENABLE=1
trap '[ -n "${STEP_PID:-}" ] && kill -TERM "$STEP_PID" 2>/dev/null' USR1
srun --ntasks="$NGPU" --ntasks-per-node="$NGPU" --cpus-per-task=$(( SLURM_CPUS_ON_NODE / NGPU )) --kill-on-bad-exit=1 \
  bash -c 'IFS=, read -ra D <<< "${CUDA_VISIBLE_DEVICES:-}"; if [[ "${D[0]:-}" == MIG-* ]]; then export CUDA_VISIBLE_DEVICES="${D[$SLURM_LOCALID]}" LOCAL_RANK=0; else export LOCAL_RANK=$SLURM_LOCALID; fi; export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS MASTER_ADDR=$(hostname) MASTER_PORT=$EF_MASTER_PORT; exec "$0" -m expertflow.diagnostics.phase2 "$@"' \
  "$PY" --model-path "$MODEL" --ref "$REF" --out "$OUT" --extra 16 --variants "$VARIANTS" --deadline "$DEADLINE" &
STEP_PID=$!
wait $STEP_PID; RC=$?
while kill -0 $STEP_PID 2>/dev/null; do wait $STEP_PID; RC=$?; done
echo "== end $(date -Is) rc=$RC"
echo "{\"job\": \"$SLURM_JOB_ID\", \"rc\": $RC, \"end\": \"$(date -Is)\"}" > "$OUT/exit-$SLURM_JOB_ID.json"
exit $RC
