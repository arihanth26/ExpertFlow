"""Opt-in fixed-capacity execution (expertflow/fixedcap.py): multi-process gloo equivalence, configuration,
public Engine integration and the V3 plan generator. CPU only; GPU checks live in expertflow/v3/fc_gpu.py."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from expertflow import placement as pl  # noqa: E402
from expertflow.ep import EPContext  # noqa: E402
from expertflow.fixedcap import FixedCapConfig, capacity, pack, row_layout, unpack  # noqa: E402
from expertflow.testing_fc import run_local  # noqa: E402


@pytest.mark.parametrize("world", [1, 2, 4])
def test_fixedcap_layer_matches_ep_and_dense(world):
    res = run_local(world)
    bad = [r for r in res if r[1] != "ok"]
    assert not bad, bad[0][2]
    assert all(len(r[2]) >= 20 for r in res)


def test_config_validation():
    assert FixedCapConfig().to_dict()["max_tokens"] == 64
    for bad in (dict(max_tokens=0), dict(round="up"), dict(compute="loop"), dict(combine_dtype="fp8"), dict(phases=0)):
        with pytest.raises(ValueError):
            FixedCapConfig.from_dict(bad)
    with pytest.raises(ValueError, match="unknown"):
        FixedCapConfig.from_dict(dict(capacity=4))
    assert capacity(FixedCapConfig(round="pow2"), 5) == 8 and capacity(FixedCapConfig(), 5) == 5
    assert capacity(FixedCapConfig(round="pow2"), 1) == 1


def test_fixedcap_rejects_count_based_policies():
    from expertflow.testing_fc import layer, weights
    ctx = EPContext(0, 1, torch.device("cpu"))
    p = pl.Placement(np.arange(8)[None], 8)
    for pol in ("waterfill", "greedy", "v2"):
        with pytest.raises(ValueError, match="count-free"):
            layer(ctx, p, weights(), 2, pol)
    m = layer(ctx, p, weights(), 2, "primary", "ep")
    assert m.fc is None and not ctx.fixedcap


@pytest.mark.parametrize("dtype,H", [(torch.float32, 16), (torch.bfloat16, 16), (torch.bfloat16, 7)])
def test_pack_roundtrip_and_padding(dtype, H):
    R, C, k, T = 3, 5, 2, 4
    x = torch.randn(T, H).to(dtype)
    dst = torch.tensor([0, 2, 1, 1, 2, 0, 0, 1])
    slot = torch.tensor([3, 0, 1, 2, 4, 0, 1, 0])
    w = torch.rand(T, k)
    buf = pack(x, None, dst, slot, w, C, R)
    HW, RW = row_layout(H, x.element_size(), k)
    assert buf.shape == (R, C, RW) and buf.dtype == torch.int32
    xr, wr, s1 = unpack(buf.view(R * C, RW), H, dtype, k)
    xr, wr, s1 = xr.view(R, C, H), wr.view(R, C, k), s1.view(R, C, k)
    for d in range(R):
        assert torch.equal(xr[d, :T], x)  # every destination row carries the hidden state
        assert (xr[d, T:] == 0).all() and (s1[d, T:] == 0).all() and (wr[d, T:] == 0).all()  # padding selects nothing
    for t in range(T):
        for j in range(k):
            a = t * k + j
            d = int(dst[a])
            assert int(s1[d, t, j]) == int(slot[a]) + 1 and float(wr[d, t, j]) == float(w[t, j])
            for o in range(R):
                if o != d:
                    assert int(s1[o, t, j]) == 0
    valid = torch.tensor([True, False, True, True])
    buf = pack(x, valid, dst, slot, w, C, R)
    xr, wr, s1 = unpack(buf.view(R * C, RW), H, dtype, k)
    assert (s1.view(R, C, k)[:, 1] == 0).all() and (xr.view(R, C, H)[:, 1] == 0).all()


def test_public_config_validation():
    from expertflow import ConfigError, EngineConfig
    from expertflow.api import resolve_dispatch, validate_config
    from expertflow.api_types import MoEConfig
    assert MoEConfig().execution == "ep"
    assert resolve_dispatch("lookup") == "lookup" and resolve_dispatch("whole_uniform") == "whole_uniform"
    validate_config(EngineConfig(model="m", moe=MoEConfig(dispatch="lookup", execution="fixedcap")))
    for moe in (MoEConfig(execution="fast"), MoEConfig(dispatch="waterfill", execution="fixedcap"),
                MoEConfig(execution="fixedcap", fixedcap_max_tokens=0), MoEConfig(execution="fixedcap", fixedcap_compute="x")):
        with pytest.raises(ConfigError):
            validate_config(EngineConfig(model="m", moe=moe))


@pytest.mark.parametrize("kw", [dict(max_batch_size=2, execution="fixedcap"),
                                dict(max_batch_size=2, execution="fixedcap", dispatch="lookup", extra_slots=2),
                                dict(max_batch_size=2, execution="fixedcap", dispatch="whole_uniform", extra_slots=2,
                                     fixedcap_max_tokens=4)])
def test_two_process_engine_fixedcap_matches_hf(tmp_path_factory, kw):
    pytest.importorskip("transformers")
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from sdk_helpers import PROMPTS, demo_path, hf_reference, run_dist, use_cache
    cache = use_cache(tmp_path_factory.mktemp("efcache-fc"))
    path = demo_path()
    from expertflow.demo_model import build_tokenizer
    tok = build_tokenizer()
    lens = [10, 4, 7, 12, 3]
    want = [hf_reference(path, tok(p)["input_ids"], n) for p, n in zip(PROMPTS, lens)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_dist(2, cache, PROMPTS, lens, kw)
    bad = [r for r in res if r[1] != "ok"]
    assert not bad, bad[0][2]
    out = res[0][2]
    assert out["tokens"] == want and out["stream"] == want[0]
    assert out["switched"] == want
    assert out["dispatch"] == kw.get("dispatch", "primary")


def test_plan_generator(tmp_path):
    from expertflow.v3 import plans_fc
    jobs = plans_fc.write_all(tmp_path)
    import json
    names = set()
    for j in jobs:
        plan = json.loads((tmp_path / j["plan"]).read_text())
        assert plan["world"] == 8 and all("est_s" in b for b in plan["blocks"])
        for b in plan["blocks"]:
            for a in b.get("arms", []):
                names.add(a["name"])
                if a.get("exec") == "fixedcap":
                    assert a["policy"] in ("primary", "lookup", "whole_uniform")
    assert {"B16-v1-primary", "B16-v2-primary-auto", "B16-fc-primary", "B16-fc-lookup", "B16-fc-whole_uniform"} <= names
    sets = [b for j in jobs for b in json.loads((tmp_path / j["plan"]).read_text())["blocks"] if b["type"] == "v2_set"]
    assert {b["scenario"] for b in sets} == {"natural", "skew-moderate", "burst", "rank-hot"}
    assert len({b["seed"] for b in sets}) == 3 and len(sets) == 12


def test_runner_arm_fields_switch_execution():
    import types
    from expertflow.runner import Runner
    from expertflow.testing_fc import layer, weights
    ctx = EPContext(0, 1, torch.device("cpu"))
    m = layer(ctx, pl.Placement(np.arange(8)[None], 8), weights(), 2, "primary", "ep")
    fake = types.SimpleNamespace(moe={0: m}, engine=types.SimpleNamespace(controller=None), extra=0, cur_arm=None)
    Runner.apply_arm(fake, dict(name="a", placement="keep", policy="lookup", exec="fixedcap", fixedcap={"max_tokens": 8}))
    assert m.fc is not None and m.fc.max_tokens == 8 and m.disp.policy == "lookup" and ctx.fixedcap
    Runner.apply_arm(fake, dict(name="b", placement="keep", policy="primary"))  # arms without exec run the default path
    assert m.fc is None and not ctx.fixedcap and m.disp.policy == "primary"


def test_plan_generator_options(tmp_path):
    import json
    from expertflow.v3 import plans_fc
    jobs = plans_fc.write_all(tmp_path, compute="fold", graph=True)
    arms = [a for j in jobs for b in json.loads((tmp_path / j["plan"]).read_text())["blocks"] for a in b.get("arms", [])]
    fc = [a for a in arms if a.get("exec") == "fixedcap"]
    assert fc and all(a["fixedcap"].get("compute") == "fold" for a in fc)
    g = [a for a in fc if a["name"].startswith("B16-fc-lookup-graph")]
    assert g and all(a["fixedcap"]["graph"] and a["fixedcap"]["round"] == "pow2" for a in g)


def test_count_matches_bincount_without_host_sync():
    import torch
    from expertflow.fixedcap import _count
    g = torch.Generator().manual_seed(3)
    for n in (1, 5, 19, 128):
        idx = torch.randint(0, n, (257,), generator=g)
        assert torch.equal(_count(idx, n), torch.bincount(idx, minlength=n))
        w = torch.rand(257, generator=g)
        assert torch.allclose(_count(idx, n, w), torch.bincount(idx, weights=w, minlength=n).float())
    assert torch.equal(_count(torch.empty(0, dtype=torch.long), 4), torch.zeros(4, dtype=torch.long))
