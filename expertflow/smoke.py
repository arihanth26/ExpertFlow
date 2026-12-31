"""Local CPU smoke test: tiny random Qwen3-MoE with the real tokenizer, every block type, 2 ranks."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import plans
from .model import make_tiny_checkpoint

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def tiny_model(root):
    root = Path(root)
    ck = root / "tiny-qwen3moe"
    if (ck / "model.safetensors").exists():
        return ck
    from huggingface_hub import hf_hub_download
    make_tiny_checkpoint(ck, "qwen3_moe", E=8, layers=2, hidden=32, inter=16, k=2, vocab=151936)
    for f in TOKENIZER_FILES:
        p = hf_hub_download(plans.QWEN["repo"], f, revision=plans.QWEN["revision"], cache_dir=str(root / "hf"))
        shutil.copy(p, ck / f)
    return ck


def smoke_plan():
    p = plans.qwen_plan(world=2, seeds_dev=(1, 2, 3), seeds_test=(1, 2), n=12)
    keep = []
    for b in p["blocks"]:
        b = dict(b)
        if b["type"] == "set":
            b["n"], b["out_len"] = 12, (3, 6)
            sid = b["id"]
            if sid.startswith("w3-D-32") or sid.startswith("w3-M-burst") or sid.startswith("w3-M-reversal") or sid.startswith("w3-L-"):
                continue
        if b["type"] == "quality":
            b["tasks"] = {k: 6 for k in b["tasks"]}
            b["tasks"]["wikitext2"] = 2
            b["gsm8k_max_new"] = 8
        if b["type"] == "equivalence":
            b["n_seqs"], b["seq_len"] = 3, 24
        if b["type"] == "calibrate":
            b["n"], b["n_trace"] = 12, 12
        if b["type"] == "calib_load":
            b["n"] = 12
        keep.append(b)
    p["blocks"] = keep
    p["extra"] = 2
    for b in p["blocks"]:
        if b.get("extra") == 16:
            b["extra"] = 2
        for a in b.get("arms", []):
            if isinstance(a, dict) and a.get("extra") in (16, 32):
                a["extra"] = 2 if a["extra"] == 16 else 4
        if b.get("budget") in (16, 32):
            b["budget"] = 2 if b["budget"] == 16 else 4
        b["id"] = b["id"].replace("-16-", "-2-").replace("-32-", "-4-")
        for a in b.get("arms", []):
            if isinstance(a, dict):
                a["name"] = a["name"].replace("D16-", "D2-").replace("D32-", "D4-")
    p["margin_s"] = 5
    for b in p["blocks"]:
        b["est_s"] = 5
    p["max_batch"] = 4
    return p


def run(root="smoke", world=2, data_dir="data/prepared"):
    root = Path(root).resolve()
    ck = tiny_model(root)
    run_dir = root / f"run-{int(time.time())}"
    run_dir.mkdir(parents=True)
    plan = smoke_plan()
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=1))
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={world}", "--master_port=29601", "-m", "expertflow.runner",
           "--plan", str(run_dir / "plan.json"), "--run-dir", str(run_dir), "--model-path", str(ck), "--data-dir", str(Path(data_dir).resolve()),
           "--deadline", str(time.time() + 3600)]
    env = dict(os.environ, OMP_NUM_THREADS="1", EF_DEBUG_SYNC=os.environ.get("EF_DEBUG_SYNC", "1"))
    r = subprocess.run(cmd, env=env)
    done = {p.stem for p in (run_dir / "blocks").glob("*.json") if json.loads(p.read_text()).get("status") == "ok"}
    failed = [p.name for p in (run_dir / "blocks").glob("*.failed.*")]
    return r.returncode, run_dir, len(done), len(plan["blocks"]), failed


if __name__ == "__main__":
    rc, rd, done, total, failed = run(*sys.argv[1:2])
    print(json.dumps(dict(rc=rc, run_dir=str(rd), done=done, total=total, failed=failed)))
    sys.exit(0 if rc == 0 and done == total and not failed else 1)
