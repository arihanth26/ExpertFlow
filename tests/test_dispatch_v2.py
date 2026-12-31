"""V2 dispatch: references, torch implementation, tables, gate, and the EP layer under gloo."""
import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from expertflow import placement as pl
from expertflow.dispatch import rank_loads_from_idx, waterfill_alloc_np
from expertflow.kernels import FusedDispatch
from expertflow.kernels.selftest import check_case, make_case
from expertflow.v2 import budget, core


@st.composite
def cases(draw):
    E = draw(st.sampled_from([8, 16, 64, 128]))
    R = draw(st.sampled_from([1, 2, 4, 8]))
    per_rank_extra = draw(st.sampled_from([0, 1, 2, 4, 8]))
    extra = 0 if R == 1 else min(per_rank_extra * R, E)  # at most one extra copy per expert on average
    k = draw(st.sampled_from([1, 2, 4, 8]))
    k = min(k, E)
    T = draw(st.integers(0, 40))
    seed = draw(st.integers(0, 10_000))
    skew = draw(st.sampled_from(["zipf", "one", "uniform"]))
    return E, R, extra, k, T, seed, skew


def _ids(rng, E, R, extra, k, T, skew):
    p, _ = make_case(rng, E, R, extra, 0, k)
    ids = [make_case(rng, E, R, extra, T + (r * 5) % 3, k, skew)[1].ravel() for r in range(R)]
    return p, ids


# ------------------------------------------------------------------------------------------------
# NumPy reference properties
# ------------------------------------------------------------------------------------------------

@settings(max_examples=120, deadline=None)
@given(cases())
def test_reference_assignment_is_conservative_and_a_stable_sort(c):
    E, R, extra, k, T, seed, skew = c
    rng = np.random.default_rng(seed)
    p, ids_by_rank = _ids(rng, E, R, extra, k, T, skew)
    rr, rs, n, keyinv = core.padded_tables(p)
    C = np.stack([np.bincount(x, minlength=E) for x in ids_by_rank]).astype(np.int64)
    holds = p.holds()
    w = rng.integers(0, 4, rr.shape) * (rr >= 0)
    w[w.sum(1) == 0, 0] = 1  # weight tables always have a positive row sum (split_tables guarantees it)
    j = np.array([rng.integers(0, n[e]) for e in range(E)])
    for kind in ("alloc_global", "alloc_local", "weights", "index", "primary"):
        per_rank_A = []
        for r in range(R):
            ids = ids_by_rank[r]
            out = core.plan_ref(kind, ids, r, R, p.S, k, rr, rs, n, keyinv, C=C, w=w, j=j)
            N = len(ids)
            # every assignment goes to exactly one copy of its own logical expert
            assert (out["idx"] < n[ids]).all() and (out["idx"] >= 0).all()
            assert holds[ids, out["dst"]].all()
            assert (p.slots[out["dst"], out["slot"]] == ids).all()
            # counts and conservation
            assert out["cnt"].sum() == N
            assert np.array_equal(out["cnt"], np.bincount(out["key"], minlength=R * p.S))
            # send positions are a permutation equal to the inverse of a stable sort by key
            order = np.argsort(out["key"], kind="stable")
            inv = np.empty(N, np.int64)
            inv[order] = np.arange(N)
            assert np.array_equal(out["send_pos"], inv)
            assert np.array_equal(out["src_tok"], np.arange(N)[order] // k)
            # cumA is monotone with last column = expert demand
            cA = out["cumA"]
            assert (np.diff(cA, axis=1) >= 0).all()
            per_rank_A.append(core.local_alloc(cA, (np.cumsum(C, 0) - C)[r] if kind == "alloc_global" else np.zeros(E, np.int64), C[r]))
        if kind == "alloc_global":
            # the global allocation is honored exactly when every rank applies its offsets
            tot = np.sum(per_rank_A, 0)
            want = np.diff(np.c_[np.zeros(E, np.int64), cA], axis=1)
            assert np.array_equal(tot, want)


def test_headroom_weights_batched_equals_per_layer():
    rng = np.random.default_rng(1)
    ps = [pl.greedy_replicate(rng.gamma(0.5, size=64) + 1e-3, 8, 16) for _ in range(5)]
    rr, n, _ = core.stack_layer_tables(ps)
    c = rng.integers(0, 50, (5, 64))
    for rounds in (0, 1, 3):
        wb = core.headroom_weights(c, rr, n, 8, rounds)
        for l in range(5):
            assert np.array_equal(wb[l], core.headroom_weights(c[l], rr[l], n[l], 8, rounds))
            assert (wb[l][rr[l] < 0] == 0).all() and (wb[l].sum(1) > 0).all()


def test_onepass_allocation_quality_vs_primary_and_v1_waterfill():
    """One pass (plus one correction) should cut the busiest rank about as well as V1's 8-round waterfill."""
    rng = np.random.default_rng(2)
    rows = []
    for _ in range(60):
        E, R = 64, 8
        load = rng.gamma(0.4, size=E) + 1e-3
        p = pl.greedy_replicate(load, R, 16)
        rr, rs, n, keyinv = core.padded_tables(p)
        prob = rng.permutation(load / load.sum()) if rng.random() < 0.5 else load / load.sum()
        c = rng.multinomial(4096, prob)
        prim = np.bincount(rr[:, 0], weights=c, minlength=R).max()
        A1 = np.diff(np.c_[np.zeros(E), core.cum_alloc(c, core.headroom_weights(c, rr, n, R, 1))], axis=1)
        one = np.bincount(np.maximum(rr, 0).ravel(), weights=(A1 * (rr >= 0)).ravel(), minlength=R).max()
        Av1 = waterfill_alloc_np(c, p, 8)
        rr0 = p.replica_table()[0]
        v1 = np.bincount(np.maximum(rr0, 0).ravel(), weights=(Av1 * (rr0 >= 0)).ravel(), minlength=R).max()
        rows.append((prim, one, v1, c.sum() / R))
    rows = np.array(rows)
    print("mean busiest rank: primary %.1f one-pass %.1f v1-waterfill %.1f ideal %.1f" % tuple(rows.mean(0)))
    assert (rows[:, 1] <= rows[:, 0]).all(), rows.mean(0)  # guard: never worse than primary
    assert rows[:, 1].mean() <= rows[:, 2].mean() * 1.08, rows.mean(0)  # within 8% of V1's 8-round best response
    assert rows[:, 1].mean() < rows[:, 0].mean()


def test_count_state_prev_ema_and_idle():
    cs = core.CountState(2, 2, 3, info="ema", alpha=0.5)
    cs.update(0, [[2, 0, 0], [0, 2, 0]])
    assert np.allclose(cs.H[0], [[2, 0, 0], [0, 2, 0]])
    cs.update(0, [[0, 0, 0], [0, 0, 0]])  # idle pass: no update
    assert np.allclose(cs.H[0], [[2, 0, 0], [0, 2, 0]])
    cs.update(0, [[0, 0, 4], [0, 0, 0]])
    assert np.allclose(cs.H[0], [[1, 0, 2], [0, 1, 0]])
    cp = core.CountState(1, 2, 3, info="prev")
    cp.update(0, [[1, 1, 1], [0, 0, 0]])
    cp.update(0, [[0, 3, 0], [0, 0, 0]])
    assert np.allclose(cp.H[0], [[0, 3, 0], [0, 0, 0]])


def test_tables_valid_and_not_worse_than_primary_on_average():
    rng = np.random.default_rng(3)
    L, R, E = 6, 8, 64
    ps = [pl.greedy_replicate(rng.gamma(0.4, size=E) + 1e-3, R, 16) for _ in range(L)]
    rr, n, holds = core.stack_layer_tables(ps)
    H = np.stack([rng.multinomial(512, rng.dirichlet(np.full(E, 0.3)), size=R) for _ in range(L)]).astype(float)
    cp = core.CostParams(a_slot_us=2.0, b_tok_us=1.0, c_remote_us=0.2)
    j, cost = core.consolidate_tables(H, rr, n, cp)
    assert ((j >= 0) & (j < n)).all() and (j[n == 1] == 0).all()
    prim = core.primary_costs(H, rr, cp)
    assert cost.max(1).mean() <= prim.max(1).mean()
    jsrc, cost2 = core.local_preference(H, rr, holds, j, core.CostParams(a_slot_us=0.0, b_tok_us=0.1, c_remote_us=2.0), cost)
    assert jsrc.shape == (L, R, E) and ((jsrc >= 0) & (jsrc < n[:, None, :])).all()
    changed = jsrc != j[:, None, :]
    l_, s_, e_ = np.nonzero(changed)
    assert (rr[l_, e_, jsrc[l_, s_, e_]] == s_).all()  # only ever switches to the source's own copy
    w = core.split_tables(H, rr, n, R)
    assert (w[rr < 0] == 0).all() and (w.sum(2) > 0).all()
    sc = core.split_costs(H, rr, w, cp)
    assert sc.shape == (L, R)


def test_gate_monotone_and_closed_when_idle():
    rng = np.random.default_rng(4)
    L, R, E = 3, 8, 64
    ps = [pl.greedy_replicate(rng.gamma(0.3, size=E) + 1e-3, R, 16) for _ in range(L)]
    rr, n, _ = core.stack_layer_tables(ps)
    H = np.stack([rng.multinomial(256, rng.dirichlet(np.full(E, 0.2)), size=R) for _ in range(L)]).astype(float)
    cp = core.CostParams(a_slot_us=20.0, b_tok_us=0.1, gather_us=60.0, decide_us=30.0)
    coef = core.gate_coefficients(H, rr, n, R, cp)
    assert not core.gate_decision(coef, 0, 0, R, cp)[0]
    sav = [core.gate_decision(coef, 0, N, R, cp)[1] for N in (128, 1024, 8192, 65536, 524288)]
    assert all(b >= a - 1e-9 for a, b in zip(sav, sav[1:]))


def test_v2config_validation():
    assert core.V2Config.from_dict(dict(mode="remap")).info == "prev"
    with pytest.raises(ValueError):
        core.V2Config(mode="nope")
    with pytest.raises(ValueError):
        core.V2Config(mode="waterfill", info="ema")
    c = core.V2Config.from_dict(dict(mode="adaptive", cost=dict(a_slot_us=1.0)))
    assert c.cost.a_slot_us == 1.0 and c.piggyback and core.V2Config(mode="waterfill").piggyback is False


# ------------------------------------------------------------------------------------------------
# Torch implementation == reference
# ------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(cases())
def test_torch_fused_matches_reference(c):
    E, R, extra, k, T, seed, skew = c
    rng = np.random.default_rng(seed)
    p, ids = _ids(rng, E, R, extra, k, T, skew)
    for kind in ("alloc_global", "alloc_local", "weights", "index", "primary"):
        for rounds in ((0, 1, 2) if kind.startswith("alloc") else (1,)):
            bad = check_case(p, ids, k, kind, "torch", "cpu", rounds, np.random.default_rng(seed + 1))
            assert not bad, bad[:3]


def test_torch_fused_large_batches_sort_path():
    rng = np.random.default_rng(5)
    p, ids = _ids(rng, 128, 8, 64, 8, 1500, "zipf")  # N * E above the one-hot threshold
    for kind in ("alloc_global", "index"):
        assert not check_case(p, ids, 8, kind, "torch", "cpu", 1, rng)


def test_fused_dispatch_deterministic_and_no_replica_flag():
    p = pl.uniform(16, 4, 0)
    fd = FusedDispatch(p, "cpu", backend="torch")
    assert fd.no_replicas
    ids = torch.randint(0, 16, (40,))
    loc = torch.bincount(ids, minlength=16)
    a = fd.assign(ids, None, *[fd.plan("alloc", loc)[i] for i in (0, 2)], 2)
    b = fd.assign(ids, None, *[fd.plan("alloc", loc)[i] for i in (0, 2)], 2)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_budget_accounting():
    rep = budget.report(E=128, R=8, layers=48, hidden=2048, moe_inter=768, dtype_bytes=2, device_bytes=48 * 2**30,
                        nonexpert_bytes=3 * 2**30, kv_bytes_per_token=48 * 2 * 4 * 128 * 2, budgets=(0, 8, 16, 32, 64))
    by = {r["budget"]: r for r in rep["budgets"]}
    assert by[0]["slots_per_rank"] == 16 and by[64]["slots_per_rank"] == 24
    assert by[64]["expert_bytes_per_rank"] > by[16]["expert_bytes_per_rank"]
    assert by[16]["kv_tokens_per_rank"] > by[64]["kv_tokens_per_rank"] > 0
    assert not budget.feasible(128, 8, 12)


# ------------------------------------------------------------------------------------------------
# Through EPMoE, multi-process gloo
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("world,port", [(1, 29671), (2, 29672), (4, 29674)])
def test_v2_modes_through_ep_layer(world, port):
    from expertflow.v2.testing_v2 import run_local
    res = run_local(world, port)
    bad = [r for r in res if r[1] != "ok"]
    assert not bad, bad[0][2]
    assert all(r[2] >= 50 for r in res)
