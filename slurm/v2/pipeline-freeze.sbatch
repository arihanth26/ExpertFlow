#!/bin/bash
#SBATCH --job-name=ef2-pipe-freeze
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
# Pre-registered V2 chain, stage 2 (PREREGISTRATION.md order): freeze draft from development blocks only ->
# fresh held-out pool (built only now) -> finalize (frozen_v2.json + C plans carrying its sha256) -> C-1, then the
# other C shards afterok C-1. Nothing here reads the C pool before the freeze draft exists.
# Environment: EF2_ROOT, EF2_REL_C, optional EF_EXCLUDE_NODES.
set -euo pipefail
V=${EF2_ROOT:?}; RELC=${EF2_REL_C:?}
RUN=v2-qwen-hx00; CRUN=v2c-qwen-hx00; BAD=${EF_EXCLUDE_NODES:-}; PY="$HOME/venv-vllm/bin/python"
LEDGER=$V/ledger/ledger.jsonl
note() { echo "{\"ts\":\"$(date -Is)\",\"stage\":\"pipe-freeze\",$1}" >> "$LEDGER"; echo "$1"; }
LOCAL="${TMPDIR:-/tmp}/ef2freeze-$SLURM_JOB_ID"; mkdir -p "$LOCAL"; trap 'rm -rf "$LOCAL"' EXIT
export PYTHONPATH="$V/releases/$RELC:$HOME/scratch/expertflow-v2/pylib" HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_TELEMETRY=1
DRAFT=$V/runs/$RUN/frozen_v2.draft.json
[ -f "$DRAFT" ] || "$PY" -m expertflow.v2.plans_v2c freeze --dev-run "$V/runs/$RUN" --out "$DRAFT"
note "\"draft\":\"$DRAFT\",\"selection\":$("$PY" -c "import json; print(json.dumps(json.load(open('$DRAFT'))['selection']))")"
[ -f "$V/data/v2c/manifest.json" ] || "$PY" -m expertflow.v2.fresh_data --prepared "$V/data/prepared" --out "$V/data/v2c" --raw "$V/data/raw-v2c"
note "\"fresh_manifest_sha256\":\"$(sha256sum "$V/data/v2c/manifest.json" | cut -c1-64)\""
"$PY" -m expertflow.v2.plans_v2c finalize --draft "$DRAFT" --fresh "$V/data/v2c" --c-run "$V/runs/$CRUN" --plans "$V/plans/v2c"
CACHE="XDG_CACHE_HOME=/tmp/ef2cache-$USER,TRITON_CACHE_DIR=/tmp/ef2cache-$USER/triton,TORCHINDUCTOR_CACHE_DIR=/tmp/ef2cache-$USER/inductor,TORCH_EXTENSIONS_DIR=/tmp/ef2cache-$USER/torch_ext"
EXPM="ALL,$CACHE,EF_ROOT=$V,EF_RUN=$CRUN,EF_RELEASE=$RELC,EF_REPO=Qwen/Qwen3-30B-A3B-Instruct-2507,EF_REVISION=0d7cf23991f4"
SUB=(--account=coc --qos=coc-ice -p ice-bw-gpu --constraint=RTX-Pro-Blackwell ${BAD:+--exclude=$BAD} --gres=gpu:8 --ntasks=1
     --cpus-per-task=56 --mem=480G --signal=B:USR1@300 -t 01:00:00)
cd "$V/runs"
N=$("$PY" -c "import json; print(len(json.load(open('$V/plans/v2c/jobs.json'))))")
C1=$(sbatch --parsable -J ef2-C1 "${SUB[@]}" --export="$EXPM,EF_PLAN=v2c/qwen-v2-C-1.json" "$V/releases/$RELC/slurm/run.sbatch")
note "\"job\":\"$C1\",\"name\":\"ef2-C1\",\"plan\":\"v2c/qwen-v2-C-1.json\",\"release\":\"$RELC\""
PEERS="$C1"
for i in $(seq 2 "$N"); do
  j=$(sbatch --parsable -J "ef2-C$i" "${SUB[@]}" --dependency=afterok:$C1 --export="$EXPM,EF_PLAN=v2c/qwen-v2-C-$i.json" "$V/releases/$RELC/slurm/run.sbatch")
  PEERS="$PEERS,$j"; note "\"job\":\"$j\",\"name\":\"ef2-C$i\",\"plan\":\"v2c/qwen-v2-C-$i.json\",\"after\":\"$C1\""
done
echo "$PEERS" > "$V/runs/$CRUN/pin_peers"
