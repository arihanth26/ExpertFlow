"""CPU tests for the V2-B development analysis."""
import json

import numpy as np

from expertflow.v2 import analyze_b as ab


def _block(tmp, sc, seed, times, order):
    arms = {f"B16-{k}": dict(elapsed_s=v, itl=dict(p99=v / 10), e2e=dict(p99=v * 2)) for k, v in times.items()}
    d = dict(block_id=f"v2b-screen-{sc}-{seed}", status="ok", block=dict(scenario=sc, seed=seed, rate=None),
             result=dict(arms=arms, order=[f"B16-{k}" for k in order]))
    (tmp / f"v2b-screen-{sc}-{seed}.json").write_text(json.dumps(d))


def test_ratios_intervals_and_filters(tmp_path):
    _block(tmp_path, "a", 11, {"v1-primary": 10.0, "v2-x": 12.0, "v2-y": 8.0}, ["v1-primary", "v2-x", "v2-y"])
    _block(tmp_path, "a", 12, {"v1-primary": 10.0, "v2-x": 12.0, "v2-y": 8.0}, ["v2-y", "v1-primary", "v2-x"])
    _block(tmp_path, "b", 11, {"v1-primary": 20.0, "v2-x": 20.0, "v2-y": 20.0}, ["v2-x", "v2-y", "v1-primary"])
    (tmp_path / "v2b-screen-a-13.failed.1.json").write_text("{}")  # failed attempts are ignored
    d = dict(block_id="v2b-rate-cap50-a-21", status="ok", block=dict(scenario="a", rate="cap50"), result=dict(arms={}))
    (tmp_path / "v2b-rate-cap50-a-21.json").write_text(json.dumps(d))  # not a screen/expand block
    blocks = ab.load(tmp_path)
    assert len(blocks) == 3
    res = ab.summarize(blocks, n_boot=200)
    x = res["arms"]["v2-x"]["elapsed"]
    assert x["n"] == 3
    assert np.isclose(x["geomean"], (1.2 * 1.2 * 1.0) ** (1 / 3))
    assert np.isclose(x["per_scenario"]["a"]["geomean"], 1.2) and np.isclose(x["worst_scenario"], 1.2)
    assert x["ci95"][0] <= x["geomean"] <= x["ci95"][1]
    single = ab.summarize([b for b in blocks if b["seed"] == 11], n_boot=50)  # one block per scenario
    assert single["arms"]["v2-x"]["elapsed"]["ci95"] is None
    assert np.isclose(res["arms"]["v2-y"]["itl_p99"]["geomean"], (0.8 * 0.8 * 1.0) ** (1 / 3))
    assert "v1-primary" not in res["arms"]
    assert -1.0 <= res["drift_spearman_position_vs_log_ratio"] <= 1.0


def test_prefix_selects_other_stages(tmp_path):
    _block(tmp_path, "a", 11, {"v1-primary": 10.0, "v2-x": 12.0}, ["v1-primary", "v2-x"])
    d = dict(block_id="v3fc-set-a-41", status="ok", block=dict(scenario="a", seed=41, rate=None),
             result=dict(arms={"B16-v1-primary": dict(elapsed_s=10.0), "B16-fc-primary": dict(elapsed_s=7.0)},
                         order=["B16-fc-primary", "B16-v1-primary"]))
    (tmp_path / "v3fc-set-a-41.json").write_text(json.dumps(d))
    assert [b["id"] for b in ab.load(tmp_path)] == ["v2b-screen-a-11"]  # default: V2-B blocks only
    fc = ab.load(tmp_path, ("v3fc-set-",))
    assert [b["id"] for b in fc] == ["v3fc-set-a-41"]
    assert np.isclose(ab.summarize(fc, n_boot=20)["arms"]["fc-primary"]["elapsed"]["geomean"], 0.7)
