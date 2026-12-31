"""Regression tests for gate input construction and the gate decision (reporting only; no GPU)."""
import math

import pytest

from expertflow.report import (MIN_TAIL_EVENTS, SEALED_SETS_PER_CLASS, equivalence_verdict, finite_pos, flag, gate_decision,
                               merge_quality, pairs_for_gate)


def arm(elapsed=60.0, e2e=5.0, p95=170.0, p99=339.32, count=MIN_TAIL_EVENTS + 5, mem=10, truncated=False):
    return dict(elapsed_s=elapsed, e2e=dict(mean=e2e), itl=dict(count=count, p95=p95, p99=p99), peak_mem_bytes=mem, truncated=truncated)


def block(bid, scenario="fixed", status="ok", base=None, cand=None, incomplete=False):
    return bid, dict(status=status, block=dict(scenario=scenario),
                     result=dict(arms=dict(baseline=base or arm(), candidate=cand or arm(elapsed=62.0)), incomplete=incomplete))


def blocks_of(*items):
    return dict(items)


def test_flag_is_explicit_boolean():
    # `a and b and p99` used to return the p99 value (339) instead of a flag
    assert flag(10 and 339.32) == 1 and flag(0) == 0 and flag(None) == 0
    assert finite_pos(339.32) and not finite_pos(0) and not finite_pos(float("nan")) and not finite_pos(math.inf)
    assert not finite_pos(None) and not finite_pos(True) and not finite_pos("3")


def test_valid_sufficient_samples_noninteger_p99():
    rows, ex = pairs_for_gate(blocks_of(block("w5-P-fixed-1")), quality_ok=True, correct=True)
    assert ex == [] and len(rows) == 1
    r = rows[0]
    assert r["samples_ok"] == 1 and r["correct"] == 1 and r["quality_ok"] == 1 and r["memory_ok"] == 1
    assert r["baseline_p99"] == 339.32 and all(r[k] in (0, 1) for k in ("correct", "quality_ok", "memory_ok", "samples_ok"))


def test_insufficient_samples():
    rows, _ = pairs_for_gate(blocks_of(block("w5-P-fixed-1", base=arm(count=MIN_TAIL_EVENTS - 1))), True, True)
    assert rows[0]["samples_ok"] == 0


@pytest.mark.parametrize("bad", [None, 0, 0.0, float("nan"), float("inf"), -1.0])
def test_missing_zero_nan_inf_latency_is_excluded_with_reason(bad):
    rows, ex = pairs_for_gate(blocks_of(block("w5-P-fixed-1", cand=arm(p99=bad))), True, True)
    assert rows == [] and ex and ex[0]["pair_id"] == "w5-P-fixed-1" and "candidate_p99" in ex[0]["reason"]


def test_incomplete_and_failed_blocks_are_accounted():
    b = blocks_of(block("w5-P-fixed-1", incomplete=True), block("w5-P-fixed-2", status="failed"))
    rows, ex = pairs_for_gate(b, True, True)
    assert rows == [] and {e["pair_id"] for e in ex} == {"w5-P-fixed-1", "w5-P-fixed-2"}


def full_rows(n=SEALED_SETS_PER_CLASS, classes=("fixed", "stable", "shift")):
    items = [block(f"w5-P-{c}-{i}", scenario=c) for c in classes for i in range(1, n + 1)]
    return pairs_for_gate(dict(items), True, True)[0]


def complete_quality():
    return dict(complete=True, missing_tasks=[])


def fake_gate(rows):
    fake_gate.called = len(rows)
    return dict(returncode=0, result=dict(decision="retain_baseline", n=len(rows)))


def test_incomplete_evaluation_is_pending_not_gated():
    fake_gate.called = None
    rows = full_rows(n=3)
    g = gate_decision(rows, [], complete_quality(), dict(correct=True), fake_gate)
    assert g["status"] == "pending" and fake_gate.called is None and "missing" in g["reason"]
    assert g["counts"] == dict(fixed=3, stable=3, shift=3)


def test_unbalanced_reports_secondary_subset_separately():
    rows = full_rows(n=10, classes=("fixed",)) + full_rows(n=2, classes=("stable", "shift"))
    g = gate_decision(rows, [], complete_quality(), dict(correct=True), fake_gate)
    assert g["status"] == "pending" and g["secondary_balanced_subset"]["per_class"] == 2
    assert len(g["secondary_balanced_subset"]["dropped"]) == 8


def test_excluded_pairs_make_status_incomplete():
    rows = full_rows()
    g = gate_decision(rows[1:], [dict(pair_id=rows[0]["pair_id"], reason="x")], complete_quality(), dict(correct=True), fake_gate)
    assert g["status"] == "incomplete" and g["excluded"][0]["reason"] == "x"


def test_missing_quality_benchmarks_pending():
    g = gate_decision(full_rows(), [], dict(complete=False, missing_tasks=["mmlu"]), dict(correct=True), fake_gate)
    assert g["status"] == "pending" and "mmlu" in g["reason"]
    g = gate_decision(full_rows(), [], None, dict(correct=True), fake_gate)
    assert g["status"] == "pending"


def test_invalid_correctness_flag_is_an_error():
    rows = full_rows()
    rows[0]["correct"] = 339
    g = gate_decision(rows, [], complete_quality(), dict(correct=True), fake_gate)
    assert g["status"] == "error" and rows[0]["pair_id"] in g["reason"]


def test_complete_runs_gate_on_all_pairs():
    fake_gate.called = None
    g = gate_decision(full_rows(), [], complete_quality(), dict(correct=True), fake_gate)
    assert g["status"] == "complete" and fake_gate.called == 3 * SEALED_SETS_PER_CLASS


def test_real_gate_accepts_rows(tmp_path):
    import csv, subprocess, sys
    from pathlib import Path
    from expertflow.report import GATE_COLS
    rows = full_rows()
    p = tmp_path / "pairs.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GATE_COLS)
        w.writeheader()
        w.writerows(rows)
    gate_py = Path(__file__).resolve().parent.parent / "lab" / "gate.py"
    r = subprocess.run([sys.executable, str(gate_py), str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert '"decision"' in r.stdout


def test_merge_quality_missing_task():
    part = dict(status="ok", block_id="w5-quality-final-hellaswag", block=dict(tasks={"hellaswag": None}),
                result=dict(per_arm={"baseline": {"hellaswag": dict(mean=0.6, n=10)}}, paired={}, margins={}, verdict={"hellaswag_acc_pp": "noninferior"}))
    q = merge_quality([part])
    assert q["complete"] is False and set(q["missing_tasks"]) == {"mmlu", "gsm8k", "wikitext2"}


def test_equivalence_verdict_unverified_without_stock():
    ag = {"noise_floor_primary_batch1_vs_batched": dict(n=1000, kl_mean=0.003, top1_disagree_nontie=9),
          "hash_vs_ep_primary": dict(kl_mean=0.002, top1_disagree_nontie=10)}
    v = equivalence_verdict(ag)
    assert v["correct"] is False and "unverified" in v["reason"]
