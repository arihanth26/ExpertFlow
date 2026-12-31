"""Run the CPU-capable examples end to end (subprocesses, tiny random demo model, no download)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    e = dict(os.environ)
    e["EXPERTFLOW_CACHE"] = str(tmp_path_factory.mktemp("efcache"))
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in e.get("PYTHONPATH", "").split(os.pathsep) if p])
    e["OMP_NUM_THREADS"] = "1"
    e["CUDA_VISIBLE_DEVICES"] = ""      # examples must work without GPUs
    e.pop("EXPERTFLOW_MODEL", None)
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        e.pop(k, None)
    return e


def _run(args, env, timeout=300):
    r = subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
    assert r.returncode == 0, f"{args}\nstdout:\n{r.stdout[-3000:]}\nstderr:\n{r.stderr[-3000:]}"
    return r.stdout


def _torchrun(script, n, env):
    return _run([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}", str(EX / script)], env)


SDK_EXAMPLES = ["basic_generation.py", "batch_inference.py", "streaming.py", "cpu_demo.py", "inspect_topology.py",
                "custom_dispatch.py", "distributed_inference.py"]


def test_every_example_has_header():
    for name in SDK_EXAMPLES:
        p = EX / name
        doc = p.read_text().split('"""')
        assert len(doc) > 2 and "Prerequisites" in doc[1] and "Resources" in doc[1], p.name


@pytest.mark.parametrize("script", SDK_EXAMPLES)
def test_example_single_process(script, env):
    out = _run([sys.executable, str(EX / script)], env)
    assert out.strip()
    if script == "cpu_demo.py":
        assert "streamed text equals generate: True" in out
    if script == "custom_dispatch.py":
        assert "identical to primary: True" in out and "experimental warning raised: True" in out
    if script == "streaming.py":
        assert "cancelled" in out


def test_distributed_example_two_ranks(env):
    out = _torchrun("distributed_inference.py", 2, env)
    assert "world_size=2" in out and "completed=8" in out


def test_custom_dispatch_two_ranks(env):
    out = _torchrun("custom_dispatch.py", 2, env)
    assert "dispatch=waterfill world=2" in out
    assert "identical to primary: True" in out
