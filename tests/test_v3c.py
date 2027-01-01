"""V3-C freeze rule, held-out guard with frozen_v3.json, and analysis (CPU only, no GPU, no downloads)."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from expertflow.v3 import plans_v3c as C


def _set(d, name, sc, arms, rate=None):
    rec = dict(status="ok", block=dict(scenario=sc, rate=rate),
               result=dict(arms={f"B16-{k}": dict(elapsed_s=v) for k, v in arms.items()}))
    (d / "blocks" / f"{name}.json").write_text(json.dumps(rec))


def _dev(tmp_path):
    dev = tmp_path / "dev"
    (dev / "blocks").mkdir(parents=True)
    eq = {"v1-primary-batch1": dict(kl_mean=2e-3, top1_disagree_nontie=1),
          "B16-fc-primary": dict(kl_mean=0.0, top1_disagree_nontie=0),
          "B16-fc-whole_uniform": dict(kl_mean=0.0, top1_disagree_nontie=0),
          "B16-fc-lookup": dict(kl_mean=2e-3, top1_disagree_nontie=2),   # flips: ineligible
          "B16-fc-primary-tf": dict(kl_mean=0.0, top1_disagree_nontie=0)}  # not a candidate configuration
    (dev / "blocks" / "v3fc-equiv.json").write_text(json.dumps(dict(status="ok", result=dict(agreement=eq))))
    for sc in ("natural", "rank-hot"):
        for s in (41, 42):
            _set(dev, f"v3fc-set-{sc}-{s}", sc, {"v1-primary": 100.0, "v2-primary-auto": 104.0, "fc-primary": 73.6,
                                                "fc-whole_uniform": 73.4, "fc-lookup": 60.0})
    _set(dev, "v3fc-set-burst-41", "burst", {"v1-primary": 100.0, "fc-whole_uniform": 10.0}, rate="cap80")  # open loop
    return dev


def test_freeze_selects_simplest_tied_eligible_arm(tmp_path):
    dev = _dev(tmp_path)
    assert C.eligible(dev) == {"fc-primary", "fc-whole_uniform"}
    fz = C.freeze(dev, tmp_path / "draft.json")
    # lookup is fastest but not equivalent; whole_uniform and primary tie within 0.5% -> simpler (primary) wins
    assert fz["selection"]["arm"] == "fc-primary" and fz["selection"]["met_worst_bound"]
    cand = fz["arms"]["candidate"]
    assert cand["name"] == "C-candidate" and cand["exec"] == "fixedcap" and cand["policy"] == "primary"
    assert fz["arms"]["secondary"]["name"] == "C-v2-primary-auto"


def test_finalize_tags_every_block_and_guard_accepts_v3(tmp_path):
    from expertflow.v2 import profile_run as PR
    C.freeze(_dev(tmp_path), tmp_path / "draft.json")
    data = tmp_path / "data"
    (data / "v2c").mkdir(parents=True)
    (data / "v2c" / "manifest.json").write_text(json.dumps(dict(kept=10)))
    sha, jobs = C.finalize(tmp_path / "draft.json", data / "v2c", tmp_path / "crun", tmp_path / "plans")
    blocks = [b for j in jobs for b in json.loads((tmp_path / "plans" / j["plan"]).read_text())["blocks"]]
    assert all(b["frozen_sha256"] == sha and b["frozen_file"] == "frozen_v3.json" for b in blocks)
    assert all(b["split"].startswith("v2c") for b in blocks)
    assert not {b["seed"] for b in blocks if "seed" in b} & set(range(5001, 5011))  # disjoint from V2-C sets
    runner = SimpleNamespace(run_dir=tmp_path / "crun", data_dir=data / "prepared")
    assert PR.verify_freeze(runner, blocks[2]) == data / "v2c"
    with pytest.raises(RuntimeError):
        PR.verify_freeze(runner, dict(blocks[2], frozen_file="frozen_v2.json"))  # no V2 freeze in this run
    with pytest.raises(RuntimeError):
        PR.verify_freeze(runner, dict(blocks[2], frozen_file="../x.json"))
    with pytest.raises(SystemExit):
        C.finalize(tmp_path / "draft.json", data / "v2c", tmp_path / "crun", tmp_path / "plans")  # a freeze is final


def test_analyze_primary_and_equivalence_gate(tmp_path):
    run = tmp_path / "c"
    (run / "blocks").mkdir(parents=True)
    (run / "frozen_v3.json").write_text("{}")
    sha = hashlib.sha256((run / "frozen_v3.json").read_bytes()).hexdigest()
    assert C.analyze(run)["equivalence"] == "pending"
    for s in C.C_SEEDS:
        rec = dict(status="ok", block=dict(frozen_sha256=sha), result=dict(arms={
            "C-v1-primary": dict(elapsed_s=100.0), "C-v2-primary-auto": dict(elapsed_s=103.0),
            "C-candidate": dict(elapsed_s=74.0 + (s % 3))}))
        (run / "blocks" / f"v3c-natural-{s}.json").write_text(json.dumps(rec))
    eq = dict(status="ok", block=dict(frozen_sha256=sha), result=dict(agreement={
        "v1-primary-batch1": dict(kl_mean=2e-3), "C-candidate": dict(kl_mean=0.0, top1_disagree_nontie=0)}))
    (run / "blocks" / "v3c-equiv.json").write_text(json.dumps(eq))
    res = C.analyze(run)
    assert res["equivalence"] == "pass"
    p = res["comparisons"]["PRIMARY natural fixed-work: candidate / v1-primary"]
    assert p["n_sets"] == 10 and p["ci95"][1] < 1.0 and p["verdict"] == "faster"
    assert res["comparisons"]["natural cap80 TTFT p50: candidate / v1-primary"]["verdict"] == "pending"
