"""Public API: configuration validation, explicit errors, policies, chat, protocol conformance and a two-process
(CPU gloo) expert-parallel run through the Engine. Tiny random demo model only."""
from __future__ import annotations

import json
import subprocess
import sys
import warnings

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from sdk_helpers import DEMO, PROMPTS, demo_path, hf_reference, run_dist, use_cache  # noqa: E402

import expertflow  # noqa: E402
from expertflow import (ConfigError, Engine, EngineClosedError, EngineConfig, ExperimentalFeatureWarning,  # noqa: E402
                        ExpertFlowError, GenerationConfig, MoEConfig, UnsupportedHardwareError, UnsupportedModelError)


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return use_cache(tmp_path_factory.mktemp("efcache"))


@pytest.fixture(scope="module")
def engine(cache_dir):
    e = Engine.from_pretrained(DEMO, device="cpu")
    yield e
    e.close()


def test_import_is_light_and_exports():
    code = "import sys, expertflow; assert 'torch' not in sys.modules; print(expertflow.__version__)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip()
    for name in ("Engine", "EngineConfig", "GenerationConfig", "Response", "TokenEvent", "EngineStats", "ConfigError",
                 "UnsupportedModelError", "UnsupportedHardwareError", "EngineClosedError", "__version__"):
        assert hasattr(expertflow, name), name


@pytest.mark.parametrize("kw", [
    dict(dtype="int8"), dict(device="tpu"), dict(max_batch_size=0), dict(max_seq_len=1), dict(dispatch="fastest"),
    dict(placement="random"), dict(extra_slots=-1), dict(dispatch_info="psychic"), dict(dispatch_rounds=0),
    dict(backend="mpi"), dict(world_size=0),
])
def test_invalid_engine_config(cache_dir, kw):
    with pytest.raises(ConfigError):
        Engine.from_pretrained(DEMO, **kw)


def test_config_errors_needing_launcher(cache_dir):
    with pytest.raises(ConfigError, match="torchrun"):
        Engine.from_pretrained(DEMO, device="cpu", world_size=2)
    with pytest.raises(ConfigError, match="extra_slots"):
        Engine.from_pretrained(DEMO, device="cpu", extra_slots=2)
    with pytest.raises(ConfigError, match="expert_load"):
        Engine.from_pretrained(DEMO, device="cpu", placement="eplb")
    with pytest.raises(ConfigError):
        Engine(dict(model=DEMO))
    with pytest.raises(ConfigError):
        Engine(EngineConfig(model=""))


@pytest.mark.parametrize("bad", [dict(max_new_tokens=0), dict(temperature=-1.0), dict(top_p=0.0), dict(top_k=-1)])
def test_invalid_generation_config(engine, bad):
    with pytest.raises(ConfigError):
        engine.generate("hi", GenerationConfig(**bad))


def test_generation_input_errors(engine):
    with pytest.raises(ConfigError):
        engine.generate("")
    with pytest.raises(ConfigError):
        engine.generate(["a", "b"], [GenerationConfig()])
    with pytest.raises(ConfigError):
        engine.generate_ids([[10_000_000]])


def test_unsupported_model(cache_dir, tmp_path):
    from transformers import LlamaConfig
    LlamaConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64).save_pretrained(tmp_path)
    with pytest.raises(UnsupportedModelError):
        Engine.from_pretrained(str(tmp_path), device="cpu")


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_cuda_requested_without_gpu(cache_dir):
    with pytest.raises(UnsupportedHardwareError):
        Engine.from_pretrained(DEMO, device="cuda")


def test_closed_engine(cache_dir):
    e = Engine.from_pretrained(DEMO, device="cpu")
    e.close()
    e.close()  # idempotent
    with pytest.raises(EngineClosedError):
        e.generate("hi")
    with pytest.raises(EngineClosedError):
        e.stats()


def test_auto_dispatch_is_safe_default(cache_dir):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalFeatureWarning)
        with Engine.from_pretrained(DEMO, device="cpu") as e:
            assert e.dispatch == "primary" == expertflow.SAFE_DEFAULT_DISPATCH
            assert e.stats().dispatch == "primary"
            assert all(m.policy_args["policy"] == "primary" for m in e.moe.values())


def test_experimental_dispatch_warns_and_matches(cache_dir, engine):
    ref = engine.generate(PROMPTS[1], GenerationConfig(max_new_tokens=12)).token_ids
    with pytest.warns(ExperimentalFeatureWarning):
        e = Engine.from_pretrained(DEMO, device="cpu", dispatch="round_robin")
    with e:
        assert e.dispatch == "round_robin"
        assert e.generate(PROMPTS[1], GenerationConfig(max_new_tokens=12)).token_ids == ref


def test_load_aware_placement_with_statistics(cache_dir, engine):
    import numpy as np
    ref = engine.generate(PROMPTS[0], GenerationConfig(max_new_tokens=8)).token_ids
    load = np.random.default_rng(0).gamma(0.5, size=(len(engine.moe), 8)) + 0.01
    with pytest.warns(ExperimentalFeatureWarning):
        e = Engine.from_pretrained(DEMO, device="cpu", placement="eplb", expert_load=load)
    with e:
        assert e.generate(PROMPTS[0], GenerationConfig(max_new_tokens=8)).token_ids == ref
    with pytest.raises(ConfigError):
        Engine.from_pretrained(DEMO, device="cpu", placement="prefix", expert_load=np.ones((1, 3)))


def test_chat_uses_template(engine):
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi!"}]
    prompt = engine.apply_chat_template(msgs)
    assert prompt.endswith("<|im_start|>assistant\n")
    r = engine.chat(msgs, GenerationConfig(max_new_tokens=5))
    assert r.usage.prompt_tokens == len(engine.tokenizer(prompt, add_special_tokens=False)["input_ids"])
    evs = list(engine.stream_chat(msgs, GenerationConfig(max_new_tokens=5)))
    assert [e.token_id for e in evs] == r.token_ids


def test_protocol_methods(engine):
    from expertflow.api_types import EngineProtocol
    for name in ("generate", "stream", "chat", "cancel", "stats", "close"):
        assert callable(getattr(engine, name))
    assert isinstance(engine.config, EngineConfig)
    assert EngineProtocol is expertflow.EngineProtocol
    info = engine.model_info()
    assert info["experts"] == 8 and info["top_k"] == 2 and info["demo"] is True


def test_generate_ids_and_single_vs_list(engine):
    ids = engine._encode(PROMPTS[2])
    a = engine.generate_ids([ids], GenerationConfig(max_new_tokens=6))[0]
    b = engine.generate(PROMPTS[2], GenerationConfig(max_new_tokens=6))
    c = engine.generate([PROMPTS[2]], GenerationConfig(max_new_tokens=6))
    assert isinstance(c, list) and a.token_ids == b.token_ids == c[0].token_ids


def test_demo_model_files(cache_dir):
    p = demo_path()
    from transformers import AutoConfig
    from expertflow.model import num_experts
    cfg = AutoConfig.from_pretrained(str(p))
    assert cfg.model_type == "qwen3_moe" and num_experts(cfg) == 8 and cfg.num_experts_per_tok == 2
    assert json.loads((p / "config.json").read_text())["eos_token_id"] == 256
    assert "random" in (p / "README.md").read_text().lower()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(p))
    ids = tok("héllo")["input_ids"]
    assert tok.decode(ids) == "héllo" and max(ids) < 256


@pytest.mark.parametrize("kw", [dict(max_batch_size=2), dict(max_batch_size=2, dispatch="waterfill", extra_slots=2)])
def test_two_process_engine_matches_hf(cache_dir, kw):
    path = demo_path()
    from expertflow.demo_model import build_tokenizer
    tok = build_tokenizer()
    lens = [10, 4, 7, 12, 3]
    want = [hf_reference(path, tok(p)["input_ids"], n) for p, n in zip(PROMPTS, lens)]
    res = run_dist(2, cache_dir, PROMPTS, lens, kw)
    bad = [r for r in res if r[1] != "ok"]
    assert not bad, bad[0][2]
    out = res[0][2]
    assert out["tokens"] == want
    assert out["stream"] == want[0]
    assert out["world"] == 2 and out["completed"] == len(PROMPTS) + 1
    assert out["imbalance"] is not None and out["imbalance"] >= 1.0
    assert out["dispatch"] == kw.get("dispatch", "primary")
    assert res[1][2] == "worker refused"
