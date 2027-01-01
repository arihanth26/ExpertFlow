#!/bin/bash
#SBATCH -J ef3-fc-smoke
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH -t 00:45:00
#SBATCH -o %x-%j.out
# GPU smoke for the opt-in fixedcap execution path (docs/engine-fixedcap.md):
# expertflow.v3.fc_gpu (NCCL equivalence, CUDA graph capture, one-layer microbenchmark) with one process per
# GPU or MIG slice. No model weights. Same launch conventions as slurm/run.sbatch (one MIG UUID per rank,
# NCCL_MULTI_RANK_GPU_ENABLE=1, OS-chosen rendezvous port, compile caches on node-local disk).
#
#   sbatch -p ice-bw-gpu --constraint=RTX-Pro-Blackwell --exclude=<bad node> \
#          --export=ALL,EF3_CODE=<code snapshot dir>,EF3_OUT=<output dir> slurm/v3/fc-gpu-smoke.sbatch
#   (or -p ice-gpu --constraint=HX00 for full H100/H200 GPUs)
# optional: EF3_ARGS (extra arguments for expertflow.v3.fc_gpu, for example "--quick").
set -uo pipefail
: "${EF3_CODE:?}" "${EF3_OUT:?}"
mkdir -p "$EF3_OUT"
exec >>"$EF3_OUT/batch-$SLURM_JOB_ID.log" 2>&1
echo "== start $(date -Is) job=$SLURM_JOB_ID node=$(hostname) partition=$SLURM_JOB_PARTITION"
PY="$HOME/venv-vllm/bin/python"
export EF_MASTER_PORT="${EF_MASTER_PORT:-$("$PY" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}"
LOCAL="${TMPDIR:-/scratch/$SLURM_JOB_ID}/ef3-fc"
mkdir -p "$LOCAL"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOCAL/cache}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$LOCAL/cache/triton}" \
       TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$LOCAL/cache/inductor}" TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$LOCAL/cache/torch_ext}"
NGPU="${SLURM_GPUS_ON_NODE:-$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .)}"
[ "$NGPU" -ge 1 ] 2>/dev/null || { echo "cannot determine allocated GPUs"; exit 4; }
echo "allocated GPUs: $NGPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
{ nvidia-smi -L; nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,mig.mode.current --format=csv; nvidia-smi topo -m; } \
  > "$EF3_OUT/nvsmi-$SLURM_JOB_ID.txt" 2>&1
cp -r "$EF3_CODE" "$LOCAL/code" || { echo "cannot copy code snapshot"; exit 2; }
export PYTHONPATH="$LOCAL/code" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
       NCCL_MULTI_RANK_GPU_ENABLE=1
cd "$LOCAL/code"
echo "== fc_gpu ($NGPU ranks)"
timeout 1800 srun --ntasks="$NGPU" --ntasks-per-node="$NGPU" --cpus-per-task=$(( SLURM_CPUS_ON_NODE / NGPU )) --kill-on-bad-exit=1 \
  bash -c 'IFS=, read -ra D <<< "${CUDA_VISIBLE_DEVICES:-}"; if [[ "${D[0]:-}" == MIG-* ]]; then export CUDA_VISIBLE_DEVICES="${D[$SLURM_LOCALID]}" LOCAL_RANK=0; else export LOCAL_RANK=$SLURM_LOCALID; fi; export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS MASTER_ADDR=$(hostname) MASTER_PORT=$EF_MASTER_PORT; exec "$0" -m expertflow.v3.fc_gpu "$@"' \
  "$PY" --out "$EF3_OUT/fc_gpu-$SLURM_JOB_ID.json" ${EF3_ARGS:-}
RC=$?
echo "== end $(date -Is) rc=$RC"
exit $RC
