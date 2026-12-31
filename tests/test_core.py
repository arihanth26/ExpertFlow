import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from expertflow import placement as pl
from expertflow import reference as ref
from expertflow.dispatch import (POLICIES, TorchDispatcher, dispatch_np, occurrence_index, rank_loads_from_idx,
                                 waterfill_alloc_np, waterfill_int_np, waterfill_int_torch)


def rand_placement(rng, E, R, extra):
    load = rng.gamma(0.5, size=E) + 1e-3
    return pl.greedy_replicate(load, R, extra), load


@st.composite
def cases(draw):
    R = draw(st.sampled_from([1, 2, 3, 4]))
    per = draw(st.integers(1, 4))
    E = R * per
    extra = R * draw(st.integers(0, 2))
    extra = min(extra, E * (R - 1)) // R * R if R > 1 else 0
    T = draw(st.integers(0, 13))  # includes empty and odd batches
    k = draw(st.integers(1, min(3, E)))
    seed = draw(st.integers(0, 10_000))
    skew = draw(st.sampled_from(["uniform", "one_rank", "one_expert"]))
    return R, E, extra, T, k, seed, skew


def make_routes(rng, T, k, E, R, skew):
    if skew == "one_expert":
        topk = np.stack([np.roll(np.arange(E), -0)[:k] for _ in range(T)]) if T else np.zeros((0, k), int)
    else:
        topk = np.stack([rng.choice(E, k, replace=False) for _ in range(T)]) if T else np.zeros((0, k), int)
    src = np.zeros(T, int) if skew == "one_rank" else rng.integers(0, R, T)
    return topk.astype(np.int64), src.astype(np.int64)


def test_uniform_and_feasible_extra():
    p = pl.uniform(128, 8)
    assert p.S == 16 and (np.sort(p.slots.ravel()) == np.arange(128)).all()
    assert pl.feasible_extra(128, 8, 0.125) == 16 and pl.feasible_extra(128, 8, 0.25) == 32
    assert pl.feasible_extra(8, 8, 0.125) == 0  # Mixtral-like: 1 extra slot cannot be split equally
    p = pl.uniform(8, 4, 4)
    assert (np.bincount(p.slots.ravel(), minlength=8) >= 1).all()


def test_placement_rejects_invalid():
    with pytest.raises(ValueError):
        pl.Placement(np.array([[0, 0], [1, 2]]), 3)  # duplicate on a rank
    with pytest.raises(ValueError):
        pl.Placement(np.array([[0, 1], [1, 0]]), 3)  # expert 2 missing


@settings(max_examples=150, deadline=None)
@given(cases())
def test_dispatch_valid_and_reference_equivalent(c):
    R, E, extra, T, k, seed, skew = c
    rng = np.random.default_rng(seed)
    p, _ = rand_placement(rng, E, R, extra)
    topk, src = make_routes(rng, T, k, E, R, skew)
    H, I = 6, 4
    W13 = rng.normal(size=(E, 2 * I, H))
    W2 = rng.normal(size=(E, H, I))
    h = rng.normal(size=(T, H))
    w = rng.random((T, k))
    dense = ref.dense_moe(h, topk, w, W13, W2)
    s13, s2 = ref.materialize(p, W13, W2)
    _, _, n = p.replica_table()
    outs = {}
    for pol in POLICIES:
        for info in ("global", "local"):
            idx = dispatch_np(pol, topk, src, p, step=seed % 5, info=info)
            assert idx.shape == topk.shape
            assert ((idx >= 0) & (idx < n[topk])).all()
            out, stt = ref.ep_moe(h, topk, w, src, p, idx, s13, s2)
            assert stt["per_rank"].sum() == T * k  # conservation
            np.testing.assert_allclose(out, dense, rtol=1e-10, atol=1e-10)
            outs[(pol, info)] = rank_loads_from_idx(topk, idx, p)
    if extra == 0:  # with no replicas every dispatcher must agree
        assert len({tuple(v) for v in outs.values()}) == 1


def test_stale_map_detected():
    rng = np.random.default_rng(0)
    p = pl.uniform(4, 2)
    topk = np.array([[0, 2]])
    W13, W2 = rng.normal(size=(4, 4, 3)), rng.normal(size=(4, 3, 2))
    s13, s2 = ref.materialize(p, W13, W2)
    stale = p.slots.copy()
    stale[[0, 1]] = stale[[1, 0]]
    with pytest.raises(ValueError):
        ref.ep_moe(rng.normal(size=(1, 3)), topk, np.ones((1, 2)), np.zeros(1, int), p, np.zeros((1, 2), int), s13, s2, slot_expert=stale)


def test_greedy_matches_lab_two_replica_semantics():
    # Two copies of expert 0 on ranks 0 and 1; expert 1 single on rank 0 -> greedy sends expert-0 work to rank 1.
    p = pl.Placement(np.array([[0, 1], [0, 2]]), 3)
    topk = np.array([[0, 1], [0, 1], [0, 1], [0, 2]])
    idx = dispatch_np("greedy", topk, np.zeros(4, int), p)
    loads = rank_loads_from_idx(topk, idx, p)
    assert loads.tolist() == [4, 4]


def test_greedy_balances_better_than_round_robin_on_average():
    rng = np.random.default_rng(1)
    gains = []
    for _ in range(30):
        p, load = rand_placement(rng, 32, 4, 8)
        prob = load / load.sum()
        topk = np.stack([rng.choice(32, 4, replace=False, p=prob) for _ in range(64)])
        src = rng.integers(0, 4, 64)
        rr = rank_loads_from_idx(topk, dispatch_np("round_robin", topk, src, p), p).max()
        g = rank_loads_from_idx(topk, dispatch_np("greedy", topk, src, p), p).max()
        wf = rank_loads_from_idx(topk, dispatch_np("waterfill", topk, src, p), p).max()
        assert g <= rr + 2
        gains.append((rr - g, rr - wf))
    gains = np.array(gains)
    assert gains[:, 0].mean() >= 0 and gains[:, 1].mean() >= 0


def test_waterfill_int_conserves_and_levels():
    rng = np.random.default_rng(2)
    l = rng.integers(0, 20, (50, 4)).astype(float)
    l[rng.random((50, 4)) < 0.3] = np.inf
    l[:, 0] = np.where(np.isinf(l[:, 0]), 1.0, l[:, 0])
    c = rng.integers(0, 40, 50).astype(float)
    a = waterfill_int_np(l, c)
    assert (a.sum(1) == c).all() and (a >= 0).all() and (a[np.isinf(l)] == 0).all()
    at = waterfill_int_torch(torch.tensor(l), torch.tensor(c)).numpy()
    assert (a == at).all()


@settings(max_examples=60, deadline=None)
@given(cases())
def test_torch_dispatch_matches_numpy(c):
    R, E, extra, T, k, seed, skew = c
    rng = np.random.default_rng(seed)
    p, _ = rand_placement(rng, E, R, extra)
    topk, src = make_routes(rng, T, k, E, R, skew)
    for pol in ("primary", "round_robin", "local", "waterfill", "hash"):
        for info in ("global", "local"):
            want = dispatch_np(pol, topk, src, p, step=3, info=info)
            d = TorchDispatcher(p, "cpu", policy=pol, info=info)
            C = torch.zeros(R, E, dtype=torch.long)
            for r in range(R):
                C[r] = torch.bincount(torch.as_tensor(topk[src == r].ravel()), minlength=E)
            for r in range(R):
                m = src == r
                ids = torch.as_tensor(topk[m].ravel())
                _, _, idx = d.choose(ids, r, step=3, C=C if info == "global" else None,
                                     token_index=torch.arange(int(m.sum())).repeat_interleave(k))
                assert (idx.numpy().reshape(-1, k) == want[m]).all(), (pol, info)


def test_occurrence_index():
    x = np.array([3, 1, 3, 3, 1, 0])
    assert occurrence_index(x).tolist() == [0, 0, 1, 2, 1, 0]
    d = TorchDispatcher(pl.uniform(4, 2), "cpu")
    assert d.occurrence(torch.tensor(x)).tolist() == [0, 0, 1, 2, 1, 0]


def test_candidates_are_valid_and_include_incumbent():
    rng = np.random.default_rng(3)
    p, load = rand_placement(rng, 16, 4, 4)
    shifted = np.roll(load, 5)
    cs = pl.candidates(p, shifted)
    assert cs[0].key() == p.key() and len(cs) > 1
    for c in cs:
        c.validate()
        assert c.slots.shape == p.slots.shape


def test_slot_moves_and_alignment():
    a = pl.uniform(8, 4, 4)
    b = pl.greedy_replicate(np.arange(8.0) + 1, 4, 4)
    b2 = pl.align_slots(a, b)
    assert b2.copies() == b.copies()
    assert len(pl.slot_moves(a, b2)) <= len(pl.slot_moves(a, b))
    assert pl.slot_moves(a, a) == []


def test_heuristic_vs_exhaustive_tiny():
    rng = np.random.default_rng(4)
    gaps = []
    for _ in range(6):
        counts = rng.integers(1, 30, 4).astype(float)
        opt, _ = pl.exhaustive_best(counts, 2, 3)
        heur = pl.greedy_replicate(counts, 2, 2)
        gaps.append(pl.min_max_load(heur, counts) / opt - 1)
    assert min(gaps) >= -1e-9  # exhaustive is a true lower bound
    assert np.mean(gaps) < 0.25


def test_eplb_wrapper_labels_itself():
    p, label = pl.eplb(np.arange(16.0) + 1, 4, 4)
    p.validate()
    assert "eplb" in label.lower()
