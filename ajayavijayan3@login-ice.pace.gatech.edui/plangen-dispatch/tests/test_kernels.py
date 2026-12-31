"""Triton dispatch kernels vs the NumPy reference.

On a CUDA machine the kernels run natively (marked gpu). Without CUDA, when Triton is importable,
the same checks run in a subprocess under the Triton CPU interpreter (TRITON_INTERPRET=1 must be set
before the kernels are defined, hence the subprocess).
"""
import json
import os
import subprocess
import sys

import pytest
import torch

try:
    import triton  # noqa: F401
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_triton_kernels_match_reference_gpu():
    from expertflow.kernels.selftest import run
    res = run("triton", "cuda", quick=False)
    assert res["n_fail"] == 0, res["failures"][:5]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_torch_backend_on_gpu_matches_reference():
    from expertflow.kernels.selftest import run
    res = run("torch", "cuda", quick=True)
    assert res["n_fail"] == 0, res["failures"][:5]


@pytest.mark.skipif(not HAVE_TRITON or torch.cuda.is_available(), reason="interpreter check only on CPU machines with Triton")
def test_triton_kernels_match_reference_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1")
    p = subprocess.run([sys.executable, "-m", "expertflow.kernels.selftest", "--backend", "triton", "--device", "cpu", "--quick"],
                       env=env, capture_output=True, text=True, timeout=1500)
    out = p.stdout[p.stdout.find("{"):] if "{" in p.stdout else ""
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    res = json.loads(out)
    assert res["n_fail"] == 0 and res["cases"] > 0
