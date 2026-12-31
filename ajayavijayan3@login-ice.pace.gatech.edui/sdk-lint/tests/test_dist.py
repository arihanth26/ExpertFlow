import pytest

from expertflow.testing import run_local


@pytest.mark.parametrize("world,port", [(1, 29571), (2, 29572), (4, 29574)])
def test_distributed_ep_layer_matches_dense(world, port):
    res = run_local(world, port)
    bad = [r for r in res if r[1] != "ok"]
    assert not bad, bad[0][2]
    assert all(r[2] >= 10 for r in res)
