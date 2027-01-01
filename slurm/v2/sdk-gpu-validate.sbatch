#!/bin/bash
#SBATCH --job-name=ef-sdk-gpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --constraint=HX00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# GPU validation of the public API, examples and server for v0.1.0 (full GPUs; MIG slices cannot run torchrun as is).
#   1. pytest -m gpu: tiny demo model on CUDA vs Hugging Face CPU, Triton kernels, Qwen3-30B-A3B through the Engine
#   2. torchrun examples: tiny model on 2 GPUs (NCCL), Qwen3-30B-A3B expert-parallel on 4 GPUs
#   3. slurm/bench-serving.sbatch phases (offline + HTTP) on 1 GPU, dispatch primary (world size 1: no EP)
# Environment: EF_ROOT (code snapshot with expertflow/, tests/, examples/, slurm/), OUT (results directory).
set -uo pipefail
EF_ROOT=${EF_ROOT:?set EF_ROOT}; OUT=${OUT:?set OUT}
REPO=Qwen/Qwen3-30B-A3B-Instruct-2507; REVISION=0d7cf23991f4
PY="$HOME/venv-vllm/bin/python"
LOCAL="${TMPDIR:-/scratch/$SLURM_JOB_ID}/efsdk"; mkdir -p "$LOCAL" "$OUT"
export XDG_CACHE_HOME="$LOCAL/cache" TRITON_CACHE_DIR="$LOCAL/cache/triton" TORCHINDUCTOR_CACHE_DIR="$LOCAL/cache/inductor" \
       TORCH_EXTENSIONS_DIR="$LOCAL/cache/torch_ext" HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_TELEMETRY=1 \
       PYTHONPATH="$EF_ROOT:$HOME/scratch/expertflow-v2/pylib" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
cd "$EF_ROOT"
step() { local name=$1; shift; local t0; t0=$(date +%s); echo "== $name start $(date -Is)"; "$@" > "$OUT/$name.log" 2>&1; local rc=$?
         echo "{\"step\": \"$name\", \"rc\": $rc, \"seconds\": $(( $(date +%s) - t0 ))}" >> "$OUT/steps.jsonl"; echo "== $name rc=$rc"; }
free_port() { "$PY" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])'; }
{ date -Is; echo "job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION"; nvidia-smi -L; "$PY" -c "import torch, transformers, triton; print(torch.__version__, transformers.__version__, triton.__version__)"; } > "$OUT/env.txt" 2>&1
: > "$OUT/steps.jsonl"

step stage "$PY" -m expertflow.stage --repo "$REPO" --revision "$REVISION" --dest "$LOCAL/model" --report "$OUT/stage.json"
MODEL=$(cat "$LOCAL/model/PATH" 2>/dev/null) || { echo "staging failed"; exit 3; }
export HF_HUB_OFFLINE=1

step pytest_gpu_tiny "$PY" -m pytest -q -m gpu tests/test_gpu_sdk.py tests/test_kernels.py -p no:cacheprovider
# V3 handoff checks, once per hardware type, single process: Torch parity on CUDA and the isolated lookup timing
step v3_replay_cuda env CUDA_VISIBLE_DEVICES=0 "$PY" -m pytest -q tests/test_v3_replay.py -p no:cacheprovider
step lookup_timing sh -c "CUDA_VISIBLE_DEVICES=0 '$PY' -m expertflow.lookup_timing > '$OUT/lookup.jsonl'"
step pytest_gpu_qwen env EXPERTFLOW_GPU_MODEL="$MODEL" CUDA_VISIBLE_DEVICES=0 "$PY" -m pytest -q -m gpu tests/test_gpu_sdk.py -p no:cacheprovider
TR=("$PY" -m torch.distributed.run --standalone)
step torchrun_tiny_dist env CUDA_VISIBLE_DEVICES=0,1 "${TR[@]}" --nproc_per_node=2 examples/distributed_inference.py
step torchrun_tiny_custom env CUDA_VISIBLE_DEVICES=0,1 "${TR[@]}" --nproc_per_node=2 examples/custom_dispatch.py
step torchrun_qwen_dist env EXPERTFLOW_MODEL="$MODEL" "${TR[@]}" --nproc_per_node=4 examples/distributed_inference.py

# serving benchmark on one GPU, same phases as slurm/bench-serving.sbatch, local model path, free port
export CUDA_VISIBLE_DEVICES=0
BENCH=(--model "$MODEL" --revision "$REVISION" --device cuda --dtype bfloat16 --dispatch primary --num-gpus 1)
step bench_offline_batch "$PY" -m expertflow.bench offline "${BENCH[@]}" --exec-mode batch --workload synthetic --input-len 512 \
     --output-len 128 --len-jitter 0.25 --num-requests 256 --repeats 2 --warmup 4 --out "$OUT/offline-batch"
step bench_offline_stream "$PY" -m expertflow.bench offline "${BENCH[@]}" --exec-mode stream --concurrency 1 --workload fixed \
     --output-len 128 --num-requests 120 --repeats 2 --warmup 4 --out "$OUT/offline-stream"
PORT=$(free_port)
"$PY" -m expertflow.server --model "$MODEL" --revision "$REVISION" --device cuda --dtype bfloat16 \
    --host 127.0.0.1 --port "$PORT" --max-queue 256 --request-timeout 900 > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill -TERM $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT
READY=0
for _ in $(seq 1 360); do
  curl -sf "http://127.0.0.1:$PORT/ready" > /dev/null && { READY=1; break; }
  kill -0 $SERVER 2>/dev/null || break
  sleep 5
done
echo "{\"step\": \"server_ready\", \"rc\": $(( 1 - READY ))}" >> "$OUT/steps.jsonl"
if [ $READY = 1 ]; then
  curl -s "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json" || true
  for RATE in 0.5 1 2 4; do
    step "bench_http_rate$RATE" "$PY" -m expertflow.bench http --url "http://127.0.0.1:$PORT" --model "$MODEL" --endpoint chat \
        --workload fixed --num-requests 200 --rate "$RATE" --concurrency 64 --output-len 128 --warmup 4 \
        --num-gpus 1 --nvml-devices cuda --label "rate$RATE" --out "$OUT/http-rate$RATE"
  done
  curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics.txt" || true
fi
echo "done $(date -Is)" > "$OUT/DONE"
