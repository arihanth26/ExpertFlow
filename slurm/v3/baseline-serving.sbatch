#!/bin/bash
#SBATCH --job-name=ef3-baseline
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --constraint=HX00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=00:60:00
#SBATCH --output=%x-%j.out
# External serving baselines (docs/baselines.md). One job, N full GPUs of one type. The model is staged once to
# node-local disk; then for each engine in ENGINES: start its OpenAI-style server on 127.0.0.1 (port chosen by the
# OS), wait until it is ready, run the identical expertflow.bench http workloads, sample NVML, stop it cleanly.
#
# Pin the GPU type at submission so every engine of a campaign runs on the same hardware, for example
#   sbatch --gres=gpu:h200:1 --export=ALL,EF_ROOT=...,OUT=... slurm/v3/baseline-serving.sbatch
# OUT/campaign.json records GPU, model revision and workload parameters; a job whose hardware or settings differ
# refuses to write into the same OUT. Outputs that exist are skipped, so a job can be resubmitted to continue.
#
# Environment (defaults in brackets):
#   EF_ROOT (required)    code snapshot containing expertflow/
#   OUT (required)        results directory (persistent; one subdirectory per engine)
#   ENGINES               [vllm expertflow hf-reference]
#   SETTINGS              [closed-c32 closed-c8 closed-c1 poisson-r4 poisson-r2 poisson-r1 bursty shift]
#   SETTINGS_<engine>     per-engine override, for example SETTINGS_hf_reference="closed-c1"
#   N_REQ [200]  OUT_LEN [128]  INPUT_LEN [256 words]  WARMUP [4]  OPEN_CAP [256]  SEED [1000]
#   BURST_RATE [2]  BURSTINESS [0.25]  SHIFT_RATE [1]  SHIFT_LENS [64,1024,128,2048]
#   NUM_GPUS [1]          vLLM tensor parallel size; ExpertFlow and hf-reference serve on one GPU only
#   VLLM_EP [0]           1 adds --enable-expert-parallel (with NUM_GPUS > 1)
#   VLLM_EXTRA, EF_EXTRA  extra server flags (recorded in engine.json)
#   EF_MAX_BATCH [32]     ExpertFlow engine max batch size (server --max-concurrency is set to 2x this)
#   MAX_MODEL_LEN [4096]  context limit for every engine
#   MARGIN_S [150]        a setting starts only if its estimated time plus this margin fits before the time limit
#   SMOKE [0]             1: harness check; 20 requests, OUT_LEN 64, settings "closed-c4 poisson-r4"
set -uo pipefail
EF_ROOT=${EF_ROOT:?set EF_ROOT}; OUT=${OUT:?set OUT}
REPO=Qwen/Qwen3-30B-A3B-Instruct-2507; REVISION=0d7cf23991f4; SERVED=$REPO
VENV=$HOME/venv-vllm; PY=$VENV/bin/python
SMOKE=${SMOKE:-0}
ENGINES=${ENGINES:-vllm expertflow hf-reference}
if [ "$SMOKE" = 1 ]; then
  N_REQ=${N_REQ:-20}; OUT_LEN=${OUT_LEN:-64}; SETTINGS=${SETTINGS:-closed-c4 poisson-r4}
fi
SETTINGS=${SETTINGS:-closed-c32 closed-c8 closed-c1 poisson-r4 poisson-r2 poisson-r1 bursty shift}
N_REQ=${N_REQ:-200}; OUT_LEN=${OUT_LEN:-128}; INPUT_LEN=${INPUT_LEN:-256}; WARMUP=${WARMUP:-4}
OPEN_CAP=${OPEN_CAP:-256}; SEED=${SEED:-1000}; BURST_RATE=${BURST_RATE:-2}; BURSTINESS=${BURSTINESS:-0.25}
SHIFT_RATE=${SHIFT_RATE:-1}; SHIFT_LENS=${SHIFT_LENS:-64,1024,128,2048}
NUM_GPUS=${NUM_GPUS:-1}; VLLM_EP=${VLLM_EP:-0}; VLLM_EXTRA=${VLLM_EXTRA:-}; EF_EXTRA=${EF_EXTRA:-}
EF_MAX_BATCH=${EF_MAX_BATCH:-32}; MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}; MARGIN_S=${MARGIN_S:-150}
READY_TIMEOUT_S=${READY_TIMEOUT_S:-1200}

LOCAL="${TMPDIR:-/tmp/ef3-$SLURM_JOB_ID}/ef3base"; mkdir -p "$LOCAL" "$OUT"
# every cache on node-local disk (home and scratch are nearly full)
export HF_HOME="$LOCAL/hf" XDG_CACHE_HOME="$LOCAL/cache" TRITON_CACHE_DIR="$LOCAL/cache/triton" \
       TORCHINDUCTOR_CACHE_DIR="$LOCAL/cache/inductor" TORCH_EXTENSIONS_DIR="$LOCAL/cache/torch_ext" \
       VLLM_CACHE_ROOT="$LOCAL/cache/vllm" VLLM_CONFIG_ROOT="$LOCAL/config/vllm" VLLM_RPC_BASE_PATH="$LOCAL/rpc" \
       VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 CUDA_CACHE_PATH="$LOCAL/cache/nv" \
       FLASHINFER_WORKSPACE_BASE="$LOCAL/cache/flashinfer" \
       HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTHONPATH="$EF_ROOT:$HOME/scratch/expertflow-v2/pylib"
mkdir -p "$VLLM_RPC_BASE_PATH"
cd "$EF_ROOT" || exit 3
LOG="$OUT/job-$SLURM_JOB_ID.jsonl"
note() { echo "{\"t\": \"$(date -Is)\", \"job\": \"$SLURM_JOB_ID\", $1}" >> "$LOG"; echo "== $1"; }

# ----------------------------------------------------------------------------------------------- time limit
JOB_END=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)" +%s 2>/dev/null) \
  || JOB_END=$(( $(date +%s) + ${WALL_MIN:-60} * 60 ))
remaining() { echo $(( JOB_END - $(date +%s) )); }

# ----------------------------------------------------------------------------------------------- environment
ENV_DIR="$OUT/env-$SLURM_JOB_ID"; mkdir -p "$ENV_DIR"
{ date -Is; echo "job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION gpus ${CUDA_VISIBLE_DEVICES:-}"; nvidia-smi -L
  nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,clocks.max.mem,power.limit --format=csv
} > "$ENV_DIR/gpu.txt" 2>&1
nvidia-smi topo -m > "$ENV_DIR/topology.txt" 2>&1
nvidia-smi topo -p2p r > "$ENV_DIR/p2p-read.txt" 2>&1
nvidia-smi -q -d CLOCK,PERFORMANCE > "$ENV_DIR/clocks.txt" 2>&1
"$PY" - > "$ENV_DIR/versions.json" 2>&1 <<'EOF'
import json, platform, sys
from importlib import metadata
out = {"python": sys.version.split()[0], "platform": platform.platform(terse=True)}
for p in ("torch", "transformers", "vllm", "triton", "flashinfer-python", "xgrammar", "sglang", "fastapi", "uvicorn",
          "httpx", "nvidia-ml-py"):
    try:
        out[p] = metadata.version(p)
    except Exception:
        out[p] = None
try:
    import torch
    out["cuda_runtime"] = torch.version.cuda
except Exception:
    pass
print(json.dumps(out, indent=1))
EOF
# the job's CUDA devices -> NVML indices (NVML ignores CUDA_VISIBLE_DEVICES); clients then sample exactly these
# GPUs through NVML and run with no CUDA device of their own, so they never create a context on a served GPU
read -r GPU_COUNT NVML_IDX GPU_NAME < <("$PY" - 2>> "$ENV_DIR/gpu.txt" <<'EOF'
import pynvml, torch
pynvml.nvmlInit()
idx, names = [], []
for i in range(torch.cuda.device_count()):
    u = str(torch.cuda.get_device_properties(i).uuid)
    h = pynvml.nvmlDeviceGetHandleByUUID(u if u.startswith("GPU-") else "GPU-" + u)
    idx.append(str(pynvml.nvmlDeviceGetIndex(h)))
    n = pynvml.nvmlDeviceGetName(h)
    names.append(n.decode() if isinstance(n, bytes) else n)
print(len(idx), ",".join(idx) or "none", (names or ["none"])[0].replace(" ", "_"))
EOF
)
GPU_NAME=${GPU_NAME//_/ }
if [ "${GPU_COUNT:-0}" -lt "$NUM_GPUS" ]; then note "\"error\": \"need $NUM_GPUS GPUs, have ${GPU_COUNT:-0}\""; exit 3; fi
NVML_ALL=$(echo "$NVML_IDX" | cut -d, -f1-"$NUM_GPUS"); NVML_ONE=${NVML_IDX%%,*}

# ----------------------------------------------------------------------------------------------- stage model once
if ! "$PY" -m expertflow.stage --repo "$REPO" --revision "$REVISION" --dest "$LOCAL/model" \
       --report "$ENV_DIR/stage.json" > "$ENV_DIR/stage.log" 2>&1; then
  note "\"error\": \"staging failed\""; exit 3
fi
MODEL=$(cat "$LOCAL/model/PATH") || exit 3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
MODEL_SHA=$("$PY" -c "import json; print(json.load(open('$ENV_DIR/stage.json'))['revision'])")
TOK_SHA=$(cd "$MODEL" && cat tokenizer.json tokenizer_config.json $(ls chat_template* 2>/dev/null) | sha256sum | cut -c1-16)
note "\"staged\": \"$MODEL_SHA\", \"gpu\": \"$GPU_NAME\", \"gpus\": $GPU_COUNT, \"remaining_s\": $(remaining)"

# ----------------------------------------------------------------------------------------------- campaign lock
CAMPAIGN=$(printf '{"gpu_name": "%s", "num_gpus": %s, "model_revision": "%s", "tokenizer_sha256": "%s", "n_req": %s, "out_len": %s, "input_len": %s, "warmup": %s, "open_cap": %s, "seed": %s, "burst_rate": "%s", "burstiness": "%s", "shift_rate": "%s", "shift_lens": "%s", "max_model_len": %s, "smoke": %s}' \
  "$GPU_NAME" "$NUM_GPUS" "$MODEL_SHA" "$TOK_SHA" "$N_REQ" "$OUT_LEN" "$INPUT_LEN" "$WARMUP" "$OPEN_CAP" "$SEED" \
  "$BURST_RATE" "$BURSTINESS" "$SHIFT_RATE" "$SHIFT_LENS" "$MAX_MODEL_LEN" "$SMOKE")
if [ -f "$OUT/campaign.json" ]; then
  if [ "$(cat "$OUT/campaign.json")" != "$CAMPAIGN" ]; then
    note "\"error\": \"OUT/campaign.json differs from this job (hardware or settings); use a new OUT\""
    diff <(cat "$OUT/campaign.json") <(echo "$CAMPAIGN") >> "$LOG"
    exit 4
  fi
else
  echo "$CAMPAIGN" > "$OUT/campaign.json"
fi

# ----------------------------------------------------------------------------------------------- settings
# seeds differ per setting (so no prompt repeats across settings of one server lifetime, which a prefix cache
# would reward) and are the same for every engine
setting_args() {   # name -> bench arguments
  local s=$1 i
  i=$(( $(printf '%s' "$s" | cksum | cut -d' ' -f1) % 100000 ))
  local base=(--num-requests "$N_REQ" --output-len "$OUT_LEN" --seed $((SEED + i)))
  case $s in
    closed-c*) echo "${base[@]} --workload synthetic --input-len $INPUT_LEN --concurrency ${s#closed-c}" ;;
    poisson-r*) echo "${base[@]} --workload synthetic --input-len $INPUT_LEN --rate ${s#poisson-r} --concurrency $OPEN_CAP" ;;
    bursty) echo "${base[@]} --workload synthetic --input-len $INPUT_LEN --rate $BURST_RATE --burstiness $BURSTINESS --concurrency $OPEN_CAP" ;;
    shift) echo "${base[@]} --workload shift --shift-lens $SHIFT_LENS --rate $SHIFT_RATE --concurrency $OPEN_CAP" ;;
    *) return 1 ;;
  esac
}
estimate() {   # engine dir, setting -> seconds or "unknown"
  local s=$2 c rate=()
  case $s in
    closed-c*) c=${s#closed-c} ;;
    poisson-r*) c=$OPEN_CAP; rate=(--rate "${s#poisson-r}") ;;
    bursty) c=$OPEN_CAP; rate=(--rate "$BURST_RATE") ;;
    shift) c=$OPEN_CAP; rate=(--rate "$SHIFT_RATE") ;;
  esac
  "$PY" -m expertflow.bench.walltime --dir "$1" --n "$N_REQ" --out-len "$OUT_LEN" --concurrency "$c" "${rate[@]}"
}

free_port() { "$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
SERVER_PID=""
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill -TERM -- -"$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- -"$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
  for _ in $(seq 1 60); do   # wait until the GPUs are released before the next engine starts
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-0}" -lt 2000 ] && break; sleep 2
  done
}
trap 'stop_server' EXIT

start_server() {   # engine, engine dir -> sets SERVER_PID, PORT; writes launch.txt
  local e=$1 d=$2 pf="$2/port-$SLURM_JOB_ID" cmd
  rm -f "$pf"
  case $e in
    vllm)
      PORT=$(free_port)
      local ep=(); [ "$VLLM_EP" = 1 ] && ep=(--enable-expert-parallel)
      cmd=("$VENV/bin/vllm" serve "$MODEL" --served-model-name "$SERVED" --dtype bfloat16 --host 127.0.0.1
           --port "$PORT" --max-model-len "$MAX_MODEL_LEN" --tensor-parallel-size "$NUM_GPUS" "${ep[@]}"
           --generation-config vllm --seed 0 --disable-uvicorn-access-log $VLLM_EXTRA) ;;
    expertflow)
      cmd=("$PY" -m expertflow.server --model "$MODEL" --served-model-name "$SERVED" --dtype bfloat16 --device cuda
           --max-batch-size "$EF_MAX_BATCH" --max-seq-len "$MAX_MODEL_LEN" --max-concurrency $((2 * EF_MAX_BATCH))
           --max-queue 4096 --request-timeout 3600 --host 127.0.0.1 --port 0 --port-file "$pf" $EF_EXTRA) ;;
    hf-reference)
      cmd=("$PY" -m expertflow.bench.hf_reference --model "$MODEL" --served-model-name "$SERVED" --dtype bfloat16
           --device cuda --max-seq-len "$MAX_MODEL_LEN" --max-queue 4096 --request-timeout 3600 --host 127.0.0.1
           --port 0 --port-file "$pf") ;;
  esac
  printf '%q ' "${cmd[@]}" > "$d/launch-$SLURM_JOB_ID.txt"
  local vis=$CUDA_VISIBLE_DEVICES
  if [ "$e" != vllm ]; then vis=${CUDA_VISIBLE_DEVICES%%,*}; fi   # single-GPU servers
  CUDA_VISIBLE_DEVICES=$vis setsid "${cmd[@]}" > "$d/server-$SLURM_JOB_ID.log" 2>&1 &
  SERVER_PID=$!
  local t0; t0=$(date +%s)
  if [ "$e" != vllm ]; then
    while [ ! -s "$pf" ] && kill -0 "$SERVER_PID" 2>/dev/null && [ $(( $(date +%s) - t0 )) -lt 120 ]; do sleep 1; done
    PORT=$(cat "$pf" 2>/dev/null) || return 1
  fi
  local path=/ready; [ "$e" = vllm ] && path=/health
  while [ $(( $(date +%s) - t0 )) -lt "$READY_TIMEOUT_S" ]; do
    kill -0 "$SERVER_PID" 2>/dev/null || return 1
    if curl -sf "http://127.0.0.1:$PORT$path" > /dev/null && curl -sf "http://127.0.0.1:$PORT/v1/models" \
         > "$d/models-$SLURM_JOB_ID.json"; then
      READY_S=$(( $(date +%s) - t0 )); return 0
    fi
    sleep 3
  done
  return 1
}

engine_info() {   # engine, dir -> engine.json
  local e=$1 d=$2 ver
  case $e in
    vllm) ver=$("$PY" -c "import vllm; print(vllm.__version__)" 2>/dev/null) ;;
    expertflow) ver=$("$PY" -c "import expertflow; print(expertflow.__version__)" 2>/dev/null) ;;
    hf-reference) ver=$("$PY" -c "import transformers; print('transformers', transformers.__version__)" 2>/dev/null) ;;
  esac
  local gpus=1; [ "$e" = vllm ] && gpus=$NUM_GPUS
  E="$e" VER="$ver" GPUS="$gpus" LAUNCH="$(cat "$d/launch-$SLURM_JOB_ID.txt")" READY="$READY_S" \
  GPU_NAME="$GPU_NAME" MODEL_SHA="$MODEL_SHA" TOK_SHA="$TOK_SHA" ENV_DIR="$ENV_DIR" MODEL_DIR="$MODEL" "$PY" - \
    > "$d/engine-$SLURM_JOB_ID.json" <<'EOF'
import json, os
env = os.environ
launch = env["LAUNCH"].replace(env["MODEL_DIR"], "<staged model>")
info = {"engine": env["E"], "version": env["VER"] or None, "launch": launch, "ready_s": int(env["READY"]),
        "gpu_name": env["GPU_NAME"], "gpu_count": int(env["GPUS"]), "dtype": "bfloat16",
        "model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "model_revision": env["MODEL_SHA"],
        "tokenizer_sha256": env["TOK_SHA"]}
try:
    info["software"] = json.load(open(os.path.join(env["ENV_DIR"], "versions.json")))
except Exception:
    pass
print(json.dumps(info, indent=1))
EOF
}

# ----------------------------------------------------------------------------------------------- main loop
COMMON=(--url PLACEHOLDER --model "$SERVED" --endpoint chat --ignore-eos --warmup "$WARMUP" --timeout 3600
        --num-gpus "$NUM_GPUS")
for ENGINE in $ENGINES; do
  D="$OUT/$ENGINE"; mkdir -p "$D"
  var="SETTINGS_${ENGINE//-/_}"; ESET=${!var:-$SETTINGS}
  todo=()
  for S in $ESET; do
    setting_args "$S" > /dev/null || { note "\"error\": \"unknown setting $S\""; continue; }
    [ -f "$D/$S.json" ] || todo+=("$S")
  done
  if [ ${#todo[@]} = 0 ]; then note "\"engine\": \"$ENGINE\", \"state\": \"complete\""; continue; fi
  if [ "$(remaining)" -lt $((MARGIN_S + 300)) ]; then
    note "\"engine\": \"$ENGINE\", \"state\": \"deferred\", \"reason\": \"too little time to start a server\""
    continue
  fi
  READY_S=0
  if ! start_server "$ENGINE" "$D"; then
    note "\"engine\": \"$ENGINE\", \"state\": \"server_failed\", \"log\": \"$ENGINE/server-$SLURM_JOB_ID.log\""
    tail -n 40 "$D/server-$SLURM_JOB_ID.log"
    stop_server; continue
  fi
  engine_info "$ENGINE" "$D"
  cp "$D/engine-$SLURM_JOB_ID.json" "$D/engine.json"
  note "\"engine\": \"$ENGINE\", \"state\": \"ready\", \"ready_s\": $READY_S, \"port\": $PORT"
  ARGS=("${COMMON[@]}"); ARGS[1]="http://127.0.0.1:$PORT"
  NV=$NVML_ONE; [ "$ENGINE" = vllm ] && NV=$NVML_ALL
  ARGS+=(--engine-label "$ENGINE" --engine-info "$D/engine.json" --nvml-devices "$NV")
  # short probe (fixed prompts, closed loop, one at a time) so walltime estimates exist before the first setting
  if [ ! -f "$D/probe.json" ]; then
    CUDA_VISIBLE_DEVICES= "$PY" -m expertflow.bench http "${ARGS[@]}" --workload fixed --num-requests 3 --concurrency 1 \
        --output-len "$OUT_LEN" --label probe --out "$D/probe" > "$D/probe.log" 2>&1
  fi
  for S in "${todo[@]}"; do
    est=$(estimate "$D" "$S"); rem=$(remaining)
    if [ "$est" = unknown ] || [ $((est + MARGIN_S)) -gt "$rem" ]; then
      note "\"engine\": \"$ENGINE\", \"setting\": \"$S\", \"state\": \"deferred\", \"estimate_s\": \"$est\", \"remaining_s\": $rem"
      continue
    fi
    read -r -a SA <<< "$(setting_args "$S")"
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES= "$PY" -m expertflow.bench http "${ARGS[@]}" "${SA[@]}" --label "$S" --out "$LOCAL/$ENGINE-$S" \
        > "$D/$S.log" 2>&1
    rc=$?
    alive=1; kill -0 "$SERVER_PID" 2>/dev/null || alive=0
    if [ $rc = 0 ] && [ $alive = 1 ] && [ -f "$LOCAL/$ENGINE-$S.json" ]; then
      mv "$LOCAL/$ENGINE-$S.csv" "$D/$S.csv"; mv "$LOCAL/$ENGINE-$S.json" "$D/$S.json"   # json last: marks done
      "$PY" -m expertflow.bench.rescore "$D/$S.json" --target 250,25 --target 500,50 --target 1000,100 \
          > "$D/$S.targets.csv" 2>> "$D/$S.log"
    elif [ -f "$LOCAL/$ENGINE-$S.json" ]; then   # kept for diagnosis, not counted as done
      mv "$LOCAL/$ENGINE-$S.json" "$D/$S.failed-$SLURM_JOB_ID.json"
    fi
    note "\"engine\": \"$ENGINE\", \"setting\": \"$S\", \"rc\": $rc, \"seconds\": $(( $(date +%s) - t0 )), \"estimate_s\": $est, \"server_alive\": $alive"
    [ $alive = 1 ] || { note "\"engine\": \"$ENGINE\", \"state\": \"server_died\""; break; }
  done
  curl -s "http://127.0.0.1:$PORT/metrics" > "$D/metrics-$SLURM_JOB_ID.txt" 2>/dev/null || true
  stop_server
  note "\"engine\": \"$ENGINE\", \"state\": \"stopped\""
done

# ----------------------------------------------------------------------------------------------- cross-engine checks
# over every engine in OUT (engines may have run in earlier jobs of the campaign)
for S in $(ls "$OUT"/*/*.json 2>/dev/null | xargs -n1 basename | sed 's/\.json$//' | grep -v -E '^(engine|probe|models-|engine-)|\.failed-' | sort -u); do
  files=(); for E in vllm expertflow hf-reference sglang; do [ -f "$OUT/$E/$S.json" ] && files+=("$OUT/$E/$S.json"); done
  if [ ${#files[@]} -ge 2 ]; then
    "$PY" -m expertflow.bench.crosscheck "${files[@]}" --json > "$OUT/crosscheck-$S.json"
  fi
done
"$PY" -m expertflow.bench.collect "$OUT" > "$OUT/summary.csv" 2>> "$LOG"
note "\"state\": \"job_done\", \"remaining_s\": $(remaining)"
