import pytest

from expertflow.model import make_tiny_checkpoint
from expertflow.testing import run_model_check


@pytest.mark.parametrize("model_type,world,port", [("qwen3_moe", 1, 29591), ("qwen3_moe", 2, 29592), ("mixtral", 2, 29593)])
def test_ep_model_matches_stock_hf(tmp_path, model_type, world, port):
    ck = make_tiny_checkpoint(tmp_path / model_type, model_type=model_type)
    res = run_model_check(ck, world, port, model_type)
    bad = [r for r in res if r[1] != "ok"]
    assert not bad, bad[0][2]
