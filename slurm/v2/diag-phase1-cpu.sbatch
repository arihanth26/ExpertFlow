#!/bin/bash
#SBATCH -J ef2-diag-p1
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH --constraint=cpu-gnr
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH -t 03:00:00
#SBATCH -o %x-%j.out
# Numerical-correctness Phase 1 (docs/correctness.md): stock Hugging Face Qwen3-30B-A3B references on CPU.
# float32 sdpa (truth, full per-layer captures saved), float32 eager, bfloat16 sdpa (the V1 reference
# construction), bfloat16 eager; teacher-forced self check; greedy generation on 8 chat prompts.
# No GPU, no accelerate, no device_map. Weights are staged to node-local disk and sha256-verified.
#
# usage (from the V2 root):
#   sbatch --export=ALL,EF2_ROOT=<v2 root>,EF2_CODE=<immutable code snapshot containing expertflow/>,EF2_RUN=<run name> \
#          slurm/v2/diag-phase1-cpu.sbatch
# optional: EF_DATA (default $HOME/scratch/expertflow/data/prepared, the V1 prepared data, read only),
#           EF_REPO, EF_REVISION (default the V1 Qwen pin).
# output: $EF2_ROOT/runs/$EF2_RUN/phase1/{phase1.json, inputs.pt, ref/T32/*.pt (per-layer tensors for sequences 0 and 1 plus all last-layer outputs, about 0.4 to 0.9 GB), ref/S16 (10 MB)}
set -uo pipefail
: "${EF2_ROOT:?}" "${EF2_CODE:?}" "${EF2_RUN:?}"
REPO="${EF_REPO:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
REV="${EF_REVISION:-0d7cf23991f4}"
DATA="${EF_DATA:-$HOME/scratch/expertflow/data/prepared}"
OUT="$EF2_ROOT/runs/$EF2_RUN/phase1"
mkdir -p "$OUT"
exec >>"$OUT/batch-$SLURM_JOB_ID.log" 2>&1
echo "== start $(date -Is) job=$SLURM_JOB_ID node=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?}"
lscpu > "$OUT/lscpu-$SLURM_JOB_ID.txt" 2>&1
scontrol show job "$SLURM_JOB_ID" > "$OUT/scontrol-$SLURM_JOB_ID.txt" 2>&1
PY="$HOME/venv-vllm/bin/python"
LOCAL="${TMPDIR:-/scratch/$SLURM_JOB_ID}/ef2-diag-$SLURM_JOB_ID"
mkdir -p "$LOCAL"
# compile caches on node-local disk (the home quota may be full; a full home broke Triton compiles once)
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOCAL/cache}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$LOCAL/cache/triton}" \
       TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$LOCAL/cache/inductor}" TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$LOCAL/cache/torch_ext}"
trap 'rm -rf "$LOCAL"' EXIT
cp -r "$EF2_CODE" "$LOCAL/code" || { echo "cannot copy code snapshot $EF2_CODE"; exit 2; }
export PYTHONPATH="$LOCAL/code:$EF2_ROOT/pylib" PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
T0=$(date +%s)
"$PY" -m expertflow.stage --repo "$REPO" --revision "$REV" --dest "$LOCAL/model" --report "$OUT/stage-$SLURM_JOB_ID.json" \
  || { echo "staging failed"; exit 3; }
MODEL=$(cat "$LOCAL/model/PATH")
echo "staged in $(( $(date +%s) - T0 )) s -> $MODEL"
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(( $(date -d "$END" +%s) - 600 ))
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}" HF_HUB_OFFLINE=1
"$PY" -m expertflow.diagnostics.phase1 --model-path "$MODEL" --data-dir "$DATA" --out "$OUT" \
  --threads "${SLURM_CPUS_PER_TASK:-32}" --deadline "$DEADLINE"
RC=$?
echo "== end $(date -Is) rc=$RC"
echo "{\"job\": \"$SLURM_JOB_ID\", \"rc\": $RC, \"end\": \"$(date -Is)\"}" > "$OUT/exit-$SLURM_JOB_ID.json"
exit $RC
