"""GPU checks for the public Engine (marker: gpu). Skipped without CUDA; run on a GPU node:

    python -m pytest -m gpu tests/test_gpu_sdk.py                       # one GPU: tiny model on CUDA
    EXPERTFLOW_GPU_MODEL=/path/to/Qwen3-30B-A3B-Instruct-2507 python -m pytest -m gpu tests/test_gpu_sdk.py

Two-GPU NCCL path: torchrun --nproc_per_node=2 examples/distributed_inference.py (and custom_dispatch.py).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from sdk_helpers import DEMO, PROMPTS, demo_path, hf_reference, use_cache  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return use_cache(tmp_path_factory.mktemp("efcache"))


def test_tiny_model_on_cuda_matches_hf_cpu(cache_dir):
    from expertflow import Engine, GenerationConfig
    with Engine.from_pretrained(DEMO, device="cuda", dtype="float32") as e:
        assert e.device.type == "cuda"
        for p in PROMPTS[:3]:
            ids = e._encode(p)
            assert e.generate(p, GenerationConfig(max_new_tokens=16)).token_ids == hf_reference(demo_path(), ids, 16)
        s = e.stats()
        assert s.gpu_memory_bytes and s.gpu_memory_bytes > 0


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_two_gpu_nccl_example(cache_dir):
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                        str(ROOT / "examples" / "custom_dispatch.py")], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "identical to primary: True" in r.stdout


@pytest.mark.skipif(not os.environ.get("EXPERTFLOW_GPU_MODEL"), reason="set EXPERTFLOW_GPU_MODEL to a local checkpoint")
def test_real_model_first_tokens_match_hf(cache_dir):
    """bf16 Engine (expert-parallel layers, world 1) versus stock transformers greedy decoding on the same GPU.
    bf16 noise can make long greedy continuations diverge, so only the first tokens are required to agree; the
    full agreement is printed for the record."""
    from transformers import AutoModelForCausalLM
    from expertflow import Engine, GenerationConfig
    path = os.environ["EXPERTFLOW_GPU_MODEL"]
    prompts = ["The capital of France is", "def fibonacci(n):", "Mixture-of-experts models"]
    with Engine.from_pretrained(path, max_batch_size=4) as e:
        got = [r.token_ids for r in e.generate(prompts, GenerationConfig(max_new_tokens=32))]
        ids = [e._encode(p) for p in prompts]
        eos = set(e.eos_ids)
    torch.cuda.empty_cache()
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
    for g, i in zip(got, ids):
        out = m.generate(torch.tensor([i], device="cuda"), max_new_tokens=32, do_sample=False)[0, len(i):].tolist()
        n = min(len(g), len(out))
        agree = next((k for k in range(n) if g[k] != out[k]), n)
        print(f"agreement {agree}/{n} tokens")
        assert agree >= min(4, n) or (out and out[0] in eos)
