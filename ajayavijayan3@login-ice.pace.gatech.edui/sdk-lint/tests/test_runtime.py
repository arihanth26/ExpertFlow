"""Continuous-batching runtime: greedy equality with stock transformers, admission, cancellation, stop strings,
sampling, sequence limits. CPU, tiny random demo model, one process."""
from __future__ import annotations

import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from sdk_helpers import DEMO, PROMPTS, demo_path, hf_reference, use_cache  # noqa: E402

from expertflow import Engine, GenerationConfig  # noqa: E402


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return use_cache(tmp_path_factory.mktemp("efcache"))


@pytest.fixture(scope="module")
def engine(cache_dir):
    e = Engine.from_pretrained(DEMO, device="cpu", max_batch_size=4)
    yield e
    e.close()


@pytest.fixture(scope="module")
def refs(engine):
    path = demo_path()
    out = {}
    for p in PROMPTS:
        ids = engine._encode(p)
        out[p] = (ids, hf_reference(path, ids, 24))
    return out


def _expect(ref, n):
    return ref[:n]


def test_uses_expert_parallel_layers(engine):
    from expertflow.ep import EPMoE
    assert all(isinstance(engine.model.model.layers[l].mlp, EPMoE) for l in engine.moe)
    assert engine.dispatch == "primary"


def test_greedy_single_prompts_match_hf(engine, refs):
    for p in PROMPTS:
        r = engine.generate(p, GenerationConfig(max_new_tokens=24))
        assert r.token_ids == refs[p][1], p
        assert r.usage.prompt_tokens == len(refs[p][0])


@pytest.mark.parametrize("max_batch", [1, 2, 3, 8])
def test_greedy_batches_match_hf(cache_dir, refs, max_batch):
    lens = [24, 5, 17, 1, 11]
    with Engine.from_pretrained(DEMO, device="cpu", max_batch_size=max_batch) as e:
        res = e.generate(PROMPTS, [GenerationConfig(max_new_tokens=n) for n in lens])
    for p, n, r in zip(PROMPTS, lens, res):
        want = _expect(refs[p][1], n)
        assert r.token_ids == want, (max_batch, p)
        assert r.finish_reason == ("stop" if want and want[-1] == 256 else "length")


def test_admission_while_decoding(engine, refs):
    long_p, others = PROMPTS[1], PROMPTS[2:]
    it = engine.stream(long_p, GenerationConfig(max_new_tokens=24))
    got, results, th = [], {}, None
    run = lambda: results.setdefault("r", engine.generate(others, GenerationConfig(max_new_tokens=12)))
    for ev in it:
        if ev.token_id >= 0:
            got.append(ev.token_id)
        if len(got) == 3 and th is None:
            th = threading.Thread(target=run)
            th.start()
    if th is None:
        run()
    else:
        th.join(120)
    assert got == refs[long_p][1]
    for p, r in zip(others, results["r"]):
        assert r.token_ids == _expect(refs[p][1], 12), p


def test_stream_matches_generate(engine):
    cfg = GenerationConfig(max_new_tokens=20)
    r = engine.generate(PROMPTS[3], cfg)
    evs = list(engine.stream(PROMPTS[3], cfg))
    assert [e.token_id for e in evs] == r.token_ids
    assert "".join(e.text for e in evs) == r.text
    assert [e.index for e in evs] == list(range(len(evs)))
    assert evs[-1].finished and evs[-1].finish_reason == r.finish_reason
    assert not any(e.finished for e in evs[:-1])
    assert r.text == engine.tokenizer.decode(r.token_ids, skip_special_tokens=True)


def test_cancel_running_request(engine):
    it = engine.stream(PROMPTS[0], GenerationConfig(max_new_tokens=1000), request_id="cancel-me")
    evs = []
    for ev in it:
        evs.append(ev)
        if len(evs) == 2:
            assert engine.cancel("cancel-me")
    assert evs[-1].finished and evs[-1].finish_reason == "cancelled"
    assert len(evs) < 1000
    assert not engine.cancel("cancel-me")
    assert not engine.cancel("no-such-request")


def test_closing_stream_cancels(engine):
    it = engine.stream(PROMPTS[0], GenerationConfig(max_new_tokens=1000))
    next(it)
    it.close()
    # the engine keeps serving
    assert engine.generate("x", GenerationConfig(max_new_tokens=2)).usage.completion_tokens >= 1


def test_stop_string(engine):
    base = engine.generate(PROMPTS[1], GenerationConfig(max_new_tokens=24))
    text = base.text
    cand = [c for c in text[1:] if c != "\ufffd" and c.strip()]
    if not cand:
        pytest.skip("random model produced no usable stop character")
    stop = cand[len(cand) // 2]
    r = engine.generate(PROMPTS[1], GenerationConfig(max_new_tokens=24, stop=[stop]))
    assert r.finish_reason == "stop"
    assert r.text == text[:text.index(stop)]
    assert stop not in r.text
    evs = list(engine.stream(PROMPTS[1], GenerationConfig(max_new_tokens=24, stop=[stop])))
    assert "".join(e.text for e in evs) == r.text


def test_sampling_seed_and_topk1(engine):
    g = engine.generate(PROMPTS[0], GenerationConfig(max_new_tokens=16))
    a = engine.generate(PROMPTS[0], GenerationConfig(max_new_tokens=16, temperature=1.0, seed=7))
    b = engine.generate(PROMPTS[0], GenerationConfig(max_new_tokens=16, temperature=1.0, seed=7))
    assert a.token_ids == b.token_ids
    k1 = engine.generate(PROMPTS[0], GenerationConfig(max_new_tokens=16, temperature=0.8, top_k=1, seed=3))
    assert k1.token_ids == g.token_ids
    tp = engine.generate(PROMPTS[0], GenerationConfig(max_new_tokens=16, temperature=0.8, top_p=1e-6, seed=3))
    assert tp.token_ids == g.token_ids
    seeds = {tuple(engine.generate(PROMPTS[0], GenerationConfig(max_new_tokens=16, temperature=1.5, seed=s)).token_ids)
             for s in range(4)}
    assert len(seeds) > 1


def test_max_seq_len_limits_generation(cache_dir):
    with Engine.from_pretrained(DEMO, device="cpu", max_seq_len=12) as e:
        ids = e._encode("abcdefghij")
        r = e.generate("abcdefghij", GenerationConfig(max_new_tokens=50))
        assert len(ids) + r.usage.completion_tokens <= 12
        if r.finish_reason == "length":
            assert len(ids) + r.usage.completion_tokens == 12
        from expertflow import ConfigError
        with pytest.raises(ConfigError):
            e.generate("x" * 20)


def test_stats_and_timing(cache_dir):
    with Engine.from_pretrained(DEMO, device="cpu") as e:
        rs = e.generate(PROMPTS[:3], GenerationConfig(max_new_tokens=6))
        s = e.stats()
        assert s.requests_completed == 3
        assert s.completion_tokens == sum(r.usage.completion_tokens for r in rs)
        assert s.prompt_tokens == sum(r.usage.prompt_tokens for r in rs)
        assert s.mean_ttft_s is not None and s.mean_ttft_s >= 0
        assert s.tokens_per_s and s.tokens_per_s > 0
        assert s.world_size == 1 and s.dispatch == "primary" and s.placement == "uniform"
        for r in rs:
            assert r.ttft_s is not None and r.latency_s >= r.ttft_s
        assert e.queue_depth()["running"] == 0
