#!/bin/bash
#SBATCH -J ef-smoke-cpu
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o %x-%j.out
# CPU smoke of an immutable release on the cluster's own software stack (gloo, 2 ranks, tiny model).
# usage: sbatch --chdir=<root> slurm/smoke-cpu.sbatch <release-hash>
set -euo pipefail
ROOT=$(pwd)
REL=$ROOT/releases/$1
OUT=$ROOT/smoke-cpu/$SLURM_JOB_ID
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 HF_HUB_DISABLE_TELEMETRY=1 EF_DEBUG_SYNC=1
cd "$REL"
PY=$HOME/venv-vllm/bin/python
$PY -c 'import torch,transformers;print("torch",torch.__version__,"transformers",transformers.__version__)'
PYTHONPATH=$REL $PY -m pytest -q $ROOT/ci/tests/test_core.py $ROOT/ci/tests/test_dist.py $ROOT/ci/tests/test_model.py -p no:cacheprovider 2>&1 | tail -5 || true
# smoke run; bounded by a stall watchdog so a hang fails fast instead of burning the allocation
$PY -c "import sys; sys.argv=['s','$OUT']; from expertflow import smoke; smoke.run('$OUT', 2, '$ROOT/data/prepared')" > "$OUT/smoke.log" 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  sleep 20
  L=$(ls -t "$OUT"/run-*/logs/rank0.log 2>/dev/null | head -1 || true)
  if [ -n "$L" ] && [ $(( $(date +%s) - $(stat -c %Y "$L") )) -gt 120 ]; then
    echo "STALL: dumping stacks"; pkill -USR2 -u $USER -f expertflow.runner || true; sleep 5
    for f in $(dirname $(dirname "$L"))/stacks-*.txt; do echo "== $f"; grep -v site-packages "$f" | head -30; done
    pkill -9 -u $USER -f expertflow.runner || true; kill -9 $P || true; exit 3
  fi
done
wait $P; RC=$?
tail -3 "$OUT/smoke.log"
exit $RC
