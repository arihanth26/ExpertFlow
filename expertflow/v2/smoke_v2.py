"""CPU end-to-end smoke of every V2 block type through the real runner (tiny random Qwen3-MoE with the
real tokenizer, gloo, 2 ranks). Scales the real V2 plans down; same block code paths.

    python -m expertflow.v2.smoke_v2 <tiny model dir with tokenizer> <data/prepared> <out dir>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import plans_v2 as P

BUDGET_MAP = {0: 0, 8: 2, 16: 2, 32: 4, 64: 6}


def _shrink_arm(a):
    a = dict(a)
    if "extra" in a:
        a["extra"] = BUDGET_MAP.get(a["extra"], 2)
    return a


def smoke_plan():
    a1, a2 = P.wave_a()
    blocks = a1["blocks"] + a2["blocks"]
    blocks += [b for b in P.wave_b_screen() if b["scenario"] in ("natural", "rank-split", "burst")]
    blocks += [b for b in P.wave_b_sweep() if b["id"].startswith(("v2b-prefill-natural", "v2b-batch4-natural"))]
    blocks += [b for b in P.wave_b_budget() if b["scenario"] == "natural" and b["budget"] in (0, 64)]
    out = []
    for b in blocks:
        b = json.loads(json.dumps(b))
        b["n"] = min(b.get("n", 8), 8)
        if b["type"] in ("v2_set", "v2_profile", "v2_calib"):
            b["out_len"] = [2, 4]
        if b["type"] == "v2_kernels":
            b["n"], b["out_len"] = 4, [2, 2]
        if b["type"] == "v2_equivalence":
            b["n_seqs"], b["seq_len"], b["gen_len"] = 3, 24, 4
        if "max_batch" in b:
            b["max_batch"] = min(b["max_batch"], 4)
        if "max_prompt_tokens" in b:
            b["max_prompt_tokens"] = 64
        b["arms"] = [_shrink_arm(x) for x in b.get("arms", [])]
        b["est_s"] = 5
        out.append(b)
    return dict(model=P.QWEN, world=2, extra=2, max_batch=4, margin_s=5, est_factor=1.0, wave="V2-smoke", blocks=out)


def run(model, data_dir, root, world=2, port=29611):
    root = Path(root).resolve()
    run_dir = root / f"v2smoke-{int(time.time())}"
    run_dir.mkdir(parents=True)
    plan = smoke_plan()
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=1))
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={world}", f"--master_port={port}", "-m", "expertflow.runner",
           "--plan", str(run_dir / "plan.json"), "--run-dir", str(run_dir), "--model-path", str(model), "--data-dir", str(data_dir),
           "--deadline", str(time.time() + 3600)]
    env = dict(os.environ, OMP_NUM_THREADS="1", EF_DEBUG_SYNC="1")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    done = {p.stem for p in (run_dir / "blocks").glob("*.json") if json.loads(p.read_text()).get("status") == "ok"}
    failed = {}
    for p in (run_dir / "blocks").glob("*.failed.*"):
        failed[p.name] = json.loads(p.read_text())["result"].get("error", "")[-1500:]
    return dict(rc=r.returncode, run_dir=str(run_dir), done=sorted(done), total=len(plan["blocks"]), failed=failed,
                stderr=r.stderr[-3000:] if r.returncode else "")


if __name__ == "__main__":
    res = run(*sys.argv[1:4])
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["rc"] == 0 and len(res["done"]) == res["total"] and not res["failed"] else 1)
