"""V2-C freeze rule, fresh-pool dedupe/split, freeze guard and analysis (no GPU, no downloads)."""
import json
from types import SimpleNamespace

import pytest

from expertflow.v2 import fresh_data as FD
from expertflow.v2 import plans_v2c as C


def _block(d, name, arms, rate=None):
    rec = dict(status="ok", block=dict(rate=rate), result=dict(arms={k: dict(elapsed_s=v) for k, v in arms.items()}))
    (d / "blocks" / f"{name}.json").write_text(json.dumps(rec))


def test_freeze_rule_and_finalize(tmp_path):
    dev = tmp_path / "dev"
    (dev / "blocks").mkdir(parents=True)
    (dev / "calib").mkdir()
    (dev / "calib" / "cost_v2.json").write_text(json.dumps(dict(a_slot_us=7.0, measured=True)))
    eq = {"v1-primary-batch1": dict(kl_mean=1e-4), "B16-v2-primary-auto": dict(top1_disagree_nontie=0, kl_mean=1e-4),
          "B16-v2-remap-ema": dict(top1_disagree_nontie=0, kl_mean=2e-4), "B16-v2-adaptive": dict(top1_disagree_nontie=2, kl_mean=1e-4)}
    (dev / "blocks" / "v2a-equiv.json").write_text(json.dumps(dict(status="ok", result=dict(agreement=eq))))
    for i, sc in enumerate(["natural", "uniform", "skew-severe"]):
        _block(dev, f"v2b-screen-{sc}-11", {"B16-v1-primary": 100.0, "B16-v2-primary-auto": 97.0 + i,
                                            "B16-v2-remap-ema": 96.8 + i, "B16-v2-adaptive": 80.0})
    _block(dev, "v2b-screen-burst-11", {"B16-v1-primary": 100.0, "B16-v2-remap-ema": 50.0}, rate="cap80")  # open loop: ignored
    fz = C.freeze(dev, tmp_path / "draft.json")
    # adaptive is fastest but fails equivalence; remap-ema and primary-auto tie within 0.5% -> simpler wins
    assert fz["selection"]["arm"] == "v2-primary-auto"
    assert fz["arms"]["candidate"]["name"] == "C-candidate"
    fresh = tmp_path / "v2c"
    fresh.mkdir()
    (fresh / "manifest.json").write_text(json.dumps(dict(kept=10)))
    sha, jobs = C.finalize(tmp_path / "draft.json", fresh, tmp_path / "crun", tmp_path / "plans")
    plan = json.loads((tmp_path / "plans" / jobs[0]["plan"]).read_text())
    assert all(b["frozen_sha256"] == sha for b in plan["blocks"])
    assert all(b.get("split", "").startswith("v2c") for b in plan["blocks"])
    with pytest.raises(SystemExit):
        C.finalize(tmp_path / "draft.json", fresh, tmp_path / "crun", tmp_path / "plans")  # a freeze is final


def test_worst_case_bound_and_costs_resolved(tmp_path):
    pick, rows = C.select({"v2-remap-ema": [0.90, 1.05], "v2-primary": [0.99, 1.0]})
    assert pick["arm"] == "v2-primary" and pick["met_worst_bound"]
    pick, _ = C.select({"v2-remap-ema": [0.90, 1.05]})
    assert pick["arm"] == "v2-remap-ema" and not pick["met_worst_bound"]


def test_fresh_dedupe_and_split():
    pool = ["Write a function to find the minimum cost path in a matrix.", "What is the capital of France?"]
    cands = [dict(rid="a", prompt="what is the CAPITAL of france"),  # exact after normalization
             dict(rid="b", prompt="Write a function to find the minimum cost path in a matrix. Use dynamic programming."),  # near
             dict(rid="c", prompt="Explain how tides are caused by the moon and the sun in simple words."),
             dict(rid="d", prompt="Explain how tides are caused by the moon and the sun in simple words.")]  # self duplicate
    kept, drop = FD.dedupe(cands, pool)
    assert [c["rid"] for c in kept] == ["c"] and drop == dict(exact=1, near=1, self=1)
    s = [FD.split_of(f"x{i}") for i in range(2000)]
    assert s == [FD.split_of(f"x{i}") for i in range(2000)]
    assert 0.10 < s.count("v2c-calib") / len(s) < 0.20


def test_fresh_splits_need_verified_freeze(tmp_path):
    from expertflow.v2 import profile_run as PR
    from expertflow.v2 import workloads_v2 as W2
    with pytest.raises(ValueError):
        W2.build("natural", "v2c-eval", 1, 4, 2, None, tmp_path)
    with pytest.raises(ValueError):
        W2.build("natural", "test", 1, 4, 2, None, tmp_path)
    runner = SimpleNamespace(run_dir=tmp_path / "run", data_dir=tmp_path / "data" / "prepared")
    (tmp_path / "run").mkdir()
    with pytest.raises(RuntimeError):
        PR.verify_freeze(runner, dict(frozen_sha256="x"))
    (tmp_path / "run" / "frozen_v2.json").write_text(json.dumps(dict(fresh_manifest_sha256="nope")))
    with pytest.raises(RuntimeError):
        PR.verify_freeze(runner, dict(frozen_sha256="x"))


def test_analyze_primary_statistic(tmp_path):
    run = tmp_path / "c"
    (run / "blocks").mkdir(parents=True)
    (run / "frozen_v2.json").write_text("{}")
    import hashlib
    sha = hashlib.sha256((run / "frozen_v2.json").read_bytes()).hexdigest()
    for s in range(5001, 5011):
        rec = dict(status="ok", block=dict(frozen_sha256=sha), result=dict(arms={
            "C-v1-primary": dict(elapsed_s=100.0), "C-v1-hash": dict(elapsed_s=104.0), "C-candidate": dict(elapsed_s=95.0 + (s % 3))}))
        (run / "blocks" / f"v2c-natural-{s}.json").write_text(json.dumps(rec))
    res = C.analyze(run)
    p = res["comparisons"]["PRIMARY natural fixed-work: candidate / v1-primary"]
    assert p["n_sets"] == 10 and p["ci95"][1] < 1.0 and p["verdict"] == "faster"
    assert res["comparisons"]["natural cap80 TPOT p50: candidate / v1-primary"]["verdict"] == "pending"
