"""V2 microbench smoke and (when the cluster tiny model and data are present) an end-to-end CPU run of
every V2 block type through the runner."""
import glob
import json
import os

import pytest


def test_microbench_quick_cpu(tmp_path):
    from expertflow.v2 import microbench
    out = tmp_path / "mb.json"
    res = microbench.main(["--out", str(out), "--device", "cpu", "--quick", "--backends", "torch"])
    d = json.loads(out.read_text())
    pols = {r["policy"] for r in d["rows"]}
    assert {"v1:primary", "v1:waterfill-global", "v2:primary", "v2:remap", "v2:waterfill-global"} <= pols
    assert all(r["decide_ms"] >= 0 for r in d["rows"]) and d["refresh"]


def test_plans_v2_write_and_shards(tmp_path):
    from expertflow.v2 import plans_v2 as P
    jobs = P.write_all(tmp_path)
    ids = [b for j in jobs for b in j["blocks"]]
    assert len(ids) == len(set(ids))
    for j in jobs:
        plan = json.loads((tmp_path / j["plan"]).read_text())
        for b in plan["blocks"]:
            assert b.get("split", "development") in ("development", "calibration")
        assert j["est_min"] * 1.5 + 10 <= 60 or len(j["blocks"]) == 1
    a1, a2 = P.wave_a()
    assert a1["blocks"][0]["type"] == "v2_calib"


def _cluster_paths():
    model = os.environ.get("EF_SMOKE_MODEL") or next(iter(sorted(glob.glob(os.path.expanduser(
        "~/scratch/expertflow/smoke-cpu/*/tiny-qwen3moe")))), None)
    data = os.environ.get("EF_SMOKE_DATA") or os.path.expanduser("~/scratch/expertflow/data/prepared")
    if model and os.path.exists(os.path.join(model, "tokenizer.json")) and os.path.exists(os.path.join(data, "prompts.jsonl")):
        return model, data
    return None


@pytest.mark.skipif(_cluster_paths() is None, reason="tiny model with tokenizer and prepared prompts not available")
def test_v2_blocks_end_to_end_cpu(tmp_path):
    from expertflow.v2.smoke_v2 import run
    model, data = _cluster_paths()
    res = run(model, data, tmp_path)
    assert res["rc"] == 0 and not res["failed"] and len(res["done"]) == res["total"], json.dumps(res, indent=1)[-6000:]
