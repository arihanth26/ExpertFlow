#!/bin/bash
#SBATCH --job-name=ef-bench-serving
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
# Serving benchmarks for the v0.1.0 release (needs expertflow/api.py Engine). Three phases, each optional:
#   1. offline: dispatch-policy comparison through the in-process Engine (identical seeded workload, ABBA order)
#   2. server:  start `python -m expertflow.server` on 127.0.0.1 inside the job
#   3. http:    streaming load test against it (TTFT / ITL / goodput), NVML sampled on the same node
# Environment:
#   EF_ROOT (required)  directory containing expertflow/ (code snapshot)
#   MODEL               default Qwen/Qwen3-30B-A3B-Instruct-2507 (revision pinned below)
#   DISPATCH            default primary,round_robin,hash,waterfill
#   PHASES              default "offline http"
#   GPU_HOUR_USD        optional, for the labelled cost estimate
# Single GPU: Engine world_size 1. For expert-parallel runs the Engine launcher decides; set NUM_GPUS accordingly.
set -euo pipefail
EF_ROOT=${EF_ROOT:?set EF_ROOT}
MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
REVISION=${REVISION:-0d7cf23991f4}
DISPATCH=${DISPATCH:-primary,round_robin,hash,waterfill}
PHASES=${PHASES:-offline http}
NUM_GPUS=${NUM_GPUS:-1}
OUT=$EF_ROOT/runs/bench-serving-$SLURM_JOB_ID
mkdir -p "$OUT"
STAGE=${TMPDIR:-/scratch/$SLURM_JOB_ID}/ef-stage
mkdir -p "$STAGE"
PY=$HOME/venv-vllm/bin/python
export PYTHONPATH=$EF_ROOT:$HOME/scratch/expertflow-v2/pylib PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$STAGE/hf
COST=()
[ -n "${GPU_HOUR_USD:-}" ] && COST=(--gpu-hour-usd "$GPU_HOUR_USD")
{ date -Is; nvidia-smi -L; "$PY" -c "import torch, transformers; print(torch.__version__, transformers.__version__)"; } > "$OUT/env.txt" 2>&1

if [[ " $PHASES " == *" offline "* ]]; then
  # batch mode: engine-side batching, throughput and E2E; stream mode at concurrency 1: per-token latency
  "$PY" -m expertflow.bench offline --model "$MODEL" --revision "$REVISION" --device cuda --dtype bfloat16 \
      --dispatch "$DISPATCH" --exec-mode batch --workload synthetic --input-len 512 --output-len 128 \
      --len-jitter 0.25 --num-requests 256 --repeats 2 --warmup 4 --num-gpus "$NUM_GPUS" "${COST[@]}" \
      --out "$OUT/offline-batch" || echo "offline batch failed rc=$?" >> "$OUT/errors.txt"
  "$PY" -m expertflow.bench offline --model "$MODEL" --revision "$REVISION" --device cuda --dtype bfloat16 \
      --dispatch "$DISPATCH" --exec-mode stream --concurrency 1 --workload fixed --output-len 128 \
      --num-requests 120 --repeats 2 --warmup 4 --num-gpus "$NUM_GPUS" "${COST[@]}" \
      --out "$OUT/offline-stream" || echo "offline stream failed rc=$?" >> "$OUT/errors.txt"
fi

if [[ " $PHASES " == *" http "* ]]; then
  PORT=$((20000 + SLURM_JOB_ID % 20000))
  "$PY" -m expertflow.server --model "$MODEL" --revision "$REVISION" --device cuda --dtype bfloat16 \
      --host 127.0.0.1 --port "$PORT" --max-queue 256 --request-timeout 900 > "$OUT/server.log" 2>&1 &
  SERVER=$!
  trap 'kill -TERM $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT
  for _ in $(seq 1 360); do
    curl -sf "http://127.0.0.1:$PORT/ready" > /dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "server exited during load" >> "$OUT/errors.txt"; exit 1; }
    sleep 5
  done
  for RATE in 0.5 1 2 4; do
    "$PY" -m expertflow.bench http --url "http://127.0.0.1:$PORT" --model "$MODEL" --endpoint chat \
        --workload fixed --num-requests 200 --rate "$RATE" --concurrency 64 --output-len 128 --warmup 4 \
        --num-gpus "$NUM_GPUS" --nvml-devices cuda "${COST[@]}" --label "rate$RATE" \
        --out "$OUT/http-rate$RATE" || echo "http rate $RATE failed rc=$?" >> "$OUT/errors.txt"
  done
  curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics.txt" || true
fi
echo done > "$OUT/DONE"
