"""Website data checks: plotted values equal the source tables, pending states, privacy and style rules.

Runs on the committed results/summary tables and the committed site data (no GPU, no model).
"""
import csv
import json
import re
from pathlib import Path

import pytest

from expertflow import site_data as sd

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results" / "summary"
SITE = ROOT / "site"


def _runs():
    return json.loads((SUMMARY / "index.json").read_text())


def _run(model):
    return next(r for r in _runs() if r.startswith(model))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Build site data without figures into a temporary copy so the committed site is untouched."""
    import shutil
    tmp = tmp_path_factory.mktemp("site")
    shutil.copytree(SITE, tmp / "site", ignore=shutil.ignore_patterns("node_modules", "dist"))
    shutil.copytree(ROOT / "plans", tmp / "plans")
    (tmp / "data").mkdir()
    shutil.copy(ROOT / "data" / "manifest.json", tmp / "data" / "manifest.json")
    sd.build(tmp, results_dir=ROOT / "results", figures=False)
    return json.loads((tmp / "site" / "data" / "site.json").read_text()), tmp


def _sets(model):
    with open(SUMMARY / _run(model) / "sets.csv", newline="") as f:
        return list(csv.DictReader(f))


def _committed_fig(fid):
    p = SITE / "data" / "figures" / f"{fid}.json"
    if not p.exists():
        pytest.skip(f"figure {fid} not built")
    return json.loads(p.read_text())


def test_dispatch_chart_equals_frozen_json():
    frozen = json.loads((SUMMARY / _run("qwen") / "frozen.json").read_text())
    fig = _committed_fig("dispatch-time")
    assert fig["data"], "chart has no values"
    for row in fig["data"]:
        c = frozen["stages"]["D"][str(row["budget"])]["comparisons"][f"D{row['budget']}-{row['policy']}"]
        assert row["time_gain_pct"] == pytest.approx(c["time_gain"][0], abs=1e-3)
        assert row["ci_lo"] == pytest.approx(c["time_gain"][1], abs=1e-3)
        assert row["ci_hi"] == pytest.approx(c["time_gain"][2], abs=1e-3)
        assert row["qualifies"] == c["qualifies"]


def test_imbalance_chart_equals_frozen_json():
    frozen = json.loads((SUMMARY / _run("qwen") / "frozen.json").read_text())
    for row in _committed_fig("imbalance-vs-time")["data"]:
        c = frozen["stages"]["D"]["16"]["comparisons"][f"D16-{row['policy']}"]
        assert row["imbalance_change_pct"] == pytest.approx(c["imbalance_change_pct"][0], abs=1e-3)
        assert row["time_gain_pct"] == pytest.approx(c["time_gain"][0], abs=1e-3)


def test_on_time_chart_equals_sets_csv():
    rows = _sets("qwen")
    for row in _committed_fig("on-time")["data"]:
        src = [float(r["slo_attainment"]) for r in rows if r["stage"] == "D" and r["arm"] == row["arm"]
               and r["scenario"] == row["scenario"] and r["slo_attainment"] != ""]
        assert len(src) == row["n_sets"]
        assert row["slo_attainment"] == pytest.approx(sum(src) / len(src), abs=1e-6)


def test_mixtral_chart_equals_sets_csv():
    rows = _sets("mixtral")
    by = {}
    for r in rows:
        if r["stage"] == "X":
            by.setdefault(r["set"], {})[r["arm"]] = float(r["elapsed_s"])
    for row in _committed_fig("mixtral-cross-check")["data"]:
        vals = [100 * (a[row["arm"]] - a["X-baseline"]) / a["X-baseline"] for s, a in by.items()
                if row["arm"] in a and "X-baseline" in a and f"-{row['scenario']}-" in s]
        assert len(vals) == row["n_sets"]
        assert row["mean_change_pct"] == pytest.approx(sum(vals) / len(vals), abs=1e-3)


def test_phase_chart_equals_calibration():
    for row in _committed_fig("layer-phases")["data"]:
        cal = json.loads((SUMMARY / _run(row["model"]) / "calibration.json").read_text())
        assert row["primary_ms"] == pytest.approx(cal["fixed/primary"]["moe"]["phase_ms"][row["phase"]]["mean"], abs=1e-3)
        assert row["round_robin_ms"] == pytest.approx(cal["fixed/round_robin"]["moe"]["phase_ms"][row["phase"]]["mean"], abs=1e-3)


def test_flips_chart_equals_equivalence():
    for row in _committed_fig("equivalence-flips")["data"]:
        eq = json.loads((SUMMARY / _run(row["model"]) / "equivalence.json").read_text())
        c = eq["verdict"]["checks"][row["check"]]
        assert row["flips"] == c["flips"] and row["ok"] == c["ok"]


def test_headline_tiles_equal_sets_csv(built):
    site, _ = built
    q = next(r for r in site["runs"].values() if r["model_key"] == "qwen")
    rows = [r for r in _sets("qwen") if r["stage"] == "D" and r["scenario"] == "fixed"]
    for t in q["headline_dev"]:
        if t["key"] in ("out_tok_s", "imbalance_mean"):
            for arm, k in (("D16-hash", "base"), ("D16-waterfill-global", "cand")):
                src = [float(r[t["key"]]) for r in rows if r["arm"] == arm]
                assert t[k] == pytest.approx(sum(src) / len(src), rel=1e-3)


def test_tile_change_lies_inside_its_interval(built):
    site, _ = built
    for run in site["runs"].values():
        for t in run.get("headline_dev") or []:
            ci = t.get("ci")
            if ci and ci[0] is not None and t.get("change_pct") is not None:
                assert min(ci) - 1e-6 <= t["change_pct"] <= max(ci) + 1e-6, t["key"]
    html = (SITE / "dist" / "results.html").read_text() if (SITE / "dist" / "results.html").exists() else ""
    for m in re.finditer(r"([+-][0-9.]+)% \((?:better|worse)\) \(paired mean over sets, 95% interval ([+-][0-9.]+)% to ([+-][0-9.]+)%\)", html):
        v, lo, hi = map(float, m.groups())
        assert lo - 0.05 <= v <= hi + 0.05


def test_sealed_scope_is_pending_while_gate_invalid(built):
    site, _ = built
    q = next(r for r in site["runs"].values() if r["model_key"] == "qwen")
    gate = json.loads((SUMMARY / _run("qwen") / "gate.json").read_text()) if (SUMMARY / _run("qwen") / "gate.json").exists() else None
    if gate is None or gate.get("returncode", 0) != 0:
        assert q["sealed"]["status"] == "pending"
        assert all(t["status"] == "pending" for t in q["headline_sealed"])


def test_completed_rejection_is_rendered(built):
    from expertflow import site_pages as sp
    site, _ = built
    q = sp.runs_by_model(site)["qwen"]
    gate = json.loads((SUMMARY / _run("qwen") / "gate.json").read_text())
    assert gate["result"]["decision"] == "reject_invalid"  # frozen V1 artifact
    assert q["sealed"]["status"] == "rejected"
    assert q["sealed"]["decision"] == "reject_invalid"
    assert q["headline_sealed"] is None
    assert "completed, rejected" in sp.gen_sealed_status(site)
    assert "rejected by the correctness gate" in sp.gen_headline(site)
    assert "Sealed quality runs are complete." in sp.gen_q5(site)


def test_later_diagnostic_is_shown_without_changing_v1(built):
    from expertflow import site_pages as sp
    site, _ = built
    q = sp.runs_by_model(site)["qwen"]
    v = json.loads((ROOT / "results" / "v2" / "correctness" / "verdict.json").read_text())
    dg = q["correctness"]["diagnostic"]
    assert dg["status"] == "ok" and dg["outcome"] == v["outcome"]
    assert dg["fp32_flips"] == v["D"]["ep-fp32-primary"]["D4"]["flips"]
    assert dg["bf16_ep_flips"] == v["M1"]["ep-bf16-primary"]["F_e"]
    assert dg["bf16_stock_flips"] == v["M1"]["ep-bf16-primary"]["F_s"]
    assert q["sealed"]["decision"] == "reject_invalid"  # the later diagnostic never changes the frozen V1 decision
    html = sp.gen_q5(site)
    assert "Later diagnostic" in html and "stays rejected" in html


def test_pending_rules():
    assert sd.check_gate(None)["status"] == "pending"
    rejected = sd.check_gate({"returncode": 0, "result": {"decision": "reject_invalid"}})
    assert rejected["status"] == "rejected"
    assert rejected["decision"] == "reject_invalid"
    assert sd.check_gate({"returncode": 1, "stderr": "ValueError"})["status"] == "pending"
    bad = [{"correct": "0", "quality_ok": "0", "memory_ok": "1", "samples_ok": "339"}]
    assert sd.check_pairs(bad)["status"] == "pending"
    good = [{"correct": "1", "quality_ok": "1", "memory_ok": "1", "samples_ok": "1"}]
    assert sd.check_pairs(good)["status"] == "ok"


def test_public_files_have_no_hosts_or_dashes():
    for p in list((SITE / "data").rglob("*")) + list((SITE / "pages").glob("*.html")) + list((SITE / "assets" / "js").glob("*.js")):
        if not p.is_file():
            continue
        txt = p.read_text(errors="ignore")
        assert not sd.HOST_RE.search(txt), f"host-like text in {p}"
        assert "\u2014" not in txt and "\u2013" not in txt, f"dash character in {p}"


def test_replay_counts_match_measured_work():
    idx = SITE / "data" / "replay" / "index.json"
    if not idx.exists():
        pytest.skip("no replay")
    for s in json.loads(idx.read_text())["scenarios"]:
        rec = json.loads((SITE / "data" / "replay" / s["file"]).read_text())
        for arm in rec["arms"].values():
            for L, steps in arm["routes"].items():
                for si, rows in enumerate(steps):
                    counts = [0] * rec["world"]
                    for r in rows:
                        for g in r[4]:
                            counts[g] += 1
                    assert counts == arm["work"][L][si], (s["id"], L, si)
            assert all(re.fullmatch(r"R\d+", q["rid"]) for q in arm["requests"])
