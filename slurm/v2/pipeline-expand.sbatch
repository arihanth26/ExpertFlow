#!/bin/bash
#SBATCH --job-name=ef2-pipe-expand
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
# Pre-registered V2 chain, stage 1 (runs after all B-screen blocks exist; no laptop needed):
#   B-expand plan (expertflow.v2.plans_v2 expand, rule fixed in JOBS.md) -> one plan per shard -> one GPU job per shard,
#   then stage 2 (pipeline-freeze.sbatch) afterok on every expand job, or at once if nothing qualifies.
# Environment: EF2_ROOT, EF2_REL_B (release used by the B jobs), EF2_REL_C (release for freeze and V2-C), optional EF_EXCLUDE_NODES.
set -euo pipefail
V=${EF2_ROOT:?}; RELB=${EF2_REL_B:?}; RELC=${EF2_REL_C:?}
RUN=v2-qwen-hx00; BAD=${EF_EXCLUDE_NODES:-}; PY="$HOME/venv-vllm/bin/python"
LEDGER=$V/ledger/ledger.jsonl
note() { echo "{\"ts\":\"$(date -Is)\",\"stage\":\"pipe-expand\",$1}" >> "$LEDGER"; echo "$1"; }
missing=$(for i in 1 2 3 4 5; do "$PY" -c "import json,sys; p=json.load(open('$V/plans/v2/qwen-v2-B-screen-$i.json')); print(' '.join(b['id'] for b in p['blocks']))"; done | tr ' ' '\n' | while read -r b; do [ -f "$V/runs/$RUN/blocks/$b.json" ] || echo "$b"; done)
[ -z "$missing" ] || { note "\"error\":\"screen blocks missing: $(echo $missing)\""; exit 2; }
PYTHONPATH="$V/releases/$RELB" "$PY" -m expertflow.v2.plans_v2 expand --run-dir "$V/runs/$RUN" --out "$V/plans/v2/qwen-v2-B-expand.json" | tee "$V/runs/$RUN/expand-pick.json"
N=$(PYTHONPATH="$V/releases/$RELB" "$PY" - "$V/plans/v2" <<'EOF'
import json, sys
from pathlib import Path
from expertflow.v2.plans_v2 import plan_of, shard
d = Path(sys.argv[1]); p = json.loads((d / "qwen-v2-B-expand.json").read_text())
sh = shard(p["blocks"], 55) if p["blocks"] else []
for i, s in enumerate(sh):
    (d / f"qwen-v2-B-expand-{i + 1}.json").write_text(json.dumps(plan_of(s, "V2-B-expand"), indent=1))
print(len(sh))
EOF
)
CACHE="XDG_CACHE_HOME=/tmp/ef2cache-$USER,TRITON_CACHE_DIR=/tmp/ef2cache-$USER/triton,TORCHINDUCTOR_CACHE_DIR=/tmp/ef2cache-$USER/inductor,TORCH_EXTENSIONS_DIR=/tmp/ef2cache-$USER/torch_ext"
EXPM="ALL,$CACHE,EF_ROOT=$V,EF_RUN=$RUN,EF_RELEASE=$RELB,EF_REPO=Qwen/Qwen3-30B-A3B-Instruct-2507,EF_REVISION=0d7cf23991f4"
IDS=()
cd "$V/runs"
for i in $(seq 1 "$N"); do
  j=$(sbatch --parsable -J "ef2-Bexp$i" --account=coc --qos=coc-ice -p ice-bw-gpu --constraint=RTX-Pro-Blackwell ${BAD:+--exclude=$BAD} \
      --gres=gpu:8 --ntasks=1 --cpus-per-task=56 --mem=480G --signal=B:USR1@300 -t 01:00:00 \
      --export="$EXPM,EF_PLAN=v2/qwen-v2-B-expand-$i.json" "$V/releases/$RELB/slurm/run.sbatch")
  IDS+=("$j"); printf ',%s' "$j" >> "$V/runs/$RUN/pin_peers"
  note "\"job\":\"$j\",\"name\":\"ef2-Bexp$i\",\"plan\":\"v2/qwen-v2-B-expand-$i.json\",\"release\":\"$RELB\""
done
DEP=""; [ ${#IDS[@]} -gt 0 ] && DEP="--dependency=afterok:$(IFS=:; echo "${IDS[*]}")"
f=$(sbatch --parsable $DEP --export="ALL,EF2_ROOT=$V,EF2_REL_C=$RELC" "$V/releases/$RELC/slurm/v2/pipeline-freeze.sbatch")
note "\"job\":\"$f\",\"name\":\"ef2-pipe-freeze\",\"after\":\"${IDS[*]:-none}\""
