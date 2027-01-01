#!/bin/bash
# ExpertFlow V2 Wave A0 (no model weights): Triton kernel selftest on GPU, GPU kernel tests, topology
# (static + NCCL), dispatch microbenchmarks on every allocated GPU in parallel. Resumable: each step
# writes <out>/<step>.done and is skipped on resubmission. Outputs are compact JSON.
# Required exports: EF2_CODE (immutable code release dir containing expertflow/ and tests/), EF2_OUT.
# Resource flags (partition, gres, constraint, time) come from the sbatch command line.
#SBATCH -J ef2-A0
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --signal=B:USR1@120
#SBATCH --output=%x-%j.out
set -uo pipefail
: "${EF2_CODE:?}" "${EF2_OUT:?}"
PY="$HOME/venv-vllm/bin/python"
# rendezvous port: ask the OS for a free one (a fixed job-id port collided on a shared node, job 8156458)
export EF_MASTER_PORT="${EF_MASTER_PORT:-$("$PY" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}"
OUT="$EF2_OUT"
mkdir -p "$OUT/logs"
exec >>"$OUT/logs/a0-$SLURM_JOB_ID.log" 2>&1
echo "== start $(date -Is) job=$SLURM_JOB_ID node=$(hostname) partition=$SLURM_JOB_PARTITION"
LOCAL="${TMPDIR:-/tmp}/ef2-$SLURM_JOB_ID"
mkdir -p "$LOCAL"
# compile caches on node-local disk (the home quota may be full; a full home broke Triton compiles once)
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOCAL/cache}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$LOCAL/cache/triton}" \
       TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$LOCAL/cache/inductor}" TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$LOCAL/cache/torch_ext}"
cp -r "$EF2_CODE" "$LOCAL/code"
export PYTHONPATH="$LOCAL/code:$HOME/scratch/expertflow-v2/pylib" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
       NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_MULTI_RANK_GPU_ENABLE=1
cd "$LOCAL/code"
NGPU="${SLURM_GPUS_ON_NODE:-$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .)}"
IFS=, read -ra DEVS <<< "${CUDA_VISIBLE_DEVICES:-}"
echo "GPUs: $NGPU (${CUDA_VISIBLE_DEVICES:-unset})"
nvidia-smi -L
step() { local n="$1"; shift; if [ -f "$OUT/$n.done" ]; then echo "skip $n"; return 0; fi
         local t0=$(date +%s); echo "== $n $(date -Is)"; if "$@"; then echo "{\"step\":\"$n\",\"seconds\":$(( $(date +%s) - t0 ))}" > "$OUT/$n.done"; else echo "FAILED $n"; fi; }

# 1. Triton kernels vs NumPy reference, full shape set (exact integer equality); expected 3-6 min
step selftest bash -c "CUDA_VISIBLE_DEVICES=${DEVS[0]:-0} '$PY' -m expertflow.kernels.selftest --backend triton --device cuda > '$OUT/selftest_triton.json'"
step selftest_torch_gpu bash -c "CUDA_VISIBLE_DEVICES=${DEVS[0]:-0} '$PY' -m expertflow.kernels.selftest --backend torch --device cuda --quick > '$OUT/selftest_torch_gpu.json'"
# 2. GPU pytest subset (kernel tests, dispatch tests on a GPU host); expected 5-10 min
step pytest_gpu bash -c "CUDA_VISIBLE_DEVICES=${DEVS[0]:-0} '$PY' -m pytest -q -p no:cacheprovider tests/test_kernels.py tests/test_dispatch_v2.py -k 'not through_ep_layer' > '$OUT/pytest_gpu.log' 2>&1"
# 3. topology: static (all GPUs in one process), then NCCL collectives with one process per GPU; 3-5 min
step topo_static "$PY" -m expertflow.v2.topology static --out "$OUT/topo_static.json"
step topo_nccl srun --ntasks="$NGPU" --ntasks-per-node="$NGPU" --cpus-per-task=$(( SLURM_CPUS_ON_NODE / NGPU )) --kill-on-bad-exit=1 \
  bash -c 'IFS=, read -ra D <<< "${CUDA_VISIBLE_DEVICES:-}"; if [[ "${D[0]:-}" == MIG-* ]]; then export CUDA_VISIBLE_DEVICES="${D[$SLURM_LOCALID]}" LOCAL_RANK=0; else export LOCAL_RANK=$SLURM_LOCALID; fi; export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS MASTER_ADDR=$(hostname) MASTER_PORT=$EF_MASTER_PORT; exec "$0" -m expertflow.v2.topology nccl --out "$1"' \
  "$PY" "$OUT/topo_nccl.json"
# 4. microbench: token sizes split over GPUs, one process per GPU in parallel; 10-20 min
TOK=(128 256 512 1024 2048 4096 8192 16384 32768 65536)
mb() {
  local pids=() i
  for ((i=0; i<NGPU; i++)); do
    local mine=""
    for ((j=i; j<${#TOK[@]}; j+=NGPU)); do mine="${mine:+$mine,}${TOK[$j]}"; done
    [ -z "$mine" ] && continue
    CUDA_VISIBLE_DEVICES="${DEVS[$i]:-$i}" "$PY" -m expertflow.v2.microbench --out "$OUT/microbench/part$i.json" --tokens "$mine" \
      > "$OUT/logs/microbench-$i.log" 2>&1 &
    pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  "$PY" - "$OUT/microbench" "$OUT/microbench.json" <<'EOF'
import glob, json, sys
parts = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/part*.json"))]
json.dump(dict(meta=[p["meta"] for p in parts], rows=[r for p in parts for r in p["rows"]], refresh=parts[0]["refresh"] if parts else []), open(sys.argv[2], "w"))
EOF
  return $rc
}
mkdir -p "$OUT/microbench"
step microbench mb
echo "== end $(date -Is)"
ls -la "$OUT"
