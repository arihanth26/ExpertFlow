"""Turn collected block records into verified tables and the gate input.

Outputs (results/summary/):
  sets.csv          one row per (set, arm) with headline metrics
  metrics.csv       long form in the kit's metrics-template.csv columns
  pairs.csv         sealed primary pairs in the kit's pairs-template.csv columns (gate input)
  gate.json         result of the kit gate (vendored unchanged in lab/gate.py) plus inputs audit
  quality.json, equivalence.json, calibration.json, frozen.json, controller.csv
Gate time metric per class: fixed-work classes use elapsed wall seconds (primary endpoint); open-loop
classes use mean end-to-end request latency at matched offered load. Tail metric: per-run ITL p95/p99
(designated per-token metric, >= 10,000 events per run required for samples_ok).
"""
from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

MIN_TAIL_EVENTS = 10_000


def _blocks(run_dir):
    out = {}
    for p in sorted(Path(run_dir, "blocks").glob("*.json")):
        if p.name.count(".") > 1:
            continue
        d = json.loads(p.read_text())
        out[d["block_id"]] = d
    return out


def _g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def set_rows(blocks, scope):
    rows = []
    for bid, d in blocks.items():
        if d["block"].get("type") != "set" or d["status"] != "ok":
            continue
        blk = d.get("resolved") or d["block"]
        for arm, s in d["result"]["arms"].items():
            rows.append(dict(scope=scope, set=bid, stage=blk.get("stage"), scenario=blk["scenario"], split=blk["split"], seed=blk["seed"],
                             arm=arm, policy=_g(s, "arm", "policy"), info=_g(s, "arm", "info"), placement=_g(s, "arm", "placement"),
                             extra=_g(s, "arm", "extra"), controller=json.dumps(_g(s, "arm", "controller")),
                             elapsed_s=s["elapsed_s"], out_tok_s=s["out_tok_s"], total_tok_s=s["total_tok_s"], req_s=s["req_s"],
                             goodput_req_s=s.get("goodput_req_s"), slo_attainment=s.get("slo_attainment"),
                             ttft_p50=_g(s, "ttft", "p50"), ttft_p95=_g(s, "ttft", "p95"), ttft_p99=_g(s, "ttft", "p99"),
                             itl_p50=_g(s, "itl", "p50"), itl_p95=_g(s, "itl", "p95"), itl_p99=_g(s, "itl", "p99"), itl_n=_g(s, "itl", "count"),
                             tpot_p50=_g(s, "tpot", "p50"), e2e_mean=_g(s, "e2e", "mean"), e2e_p95=_g(s, "e2e", "p95"), e2e_p99=_g(s, "e2e", "p99"),
                             e2e_n=_g(s, "e2e", "count"), imbalance_mean=_g(s, "moe", "imbalance", "mean"), imbalance_p99=_g(s, "moe", "imbalance", "p99"),
                             cv_mean=_g(s, "moe", "cv", "mean"), remote_fraction=_g(s, "moe", "remote_fraction"),
                             dispatch_bytes=_g(s, "moe", "dispatch_bytes"), peak_mem_gb=s["peak_mem_bytes"] / 1e9,
                             energy_j=_g(s, "energy", "joules"), j_per_tok=_g(s, "energy", "j_per_out_tok"), gpu_hours=s["gpu_hours"],
                             gpu_h_per_m_out=s["gpu_h_per_m_out"], moves=_g(s, "controller", "moves"), migr_bytes=_g(s, "controller", "bytes"),
                             plan_ms_mean=_g(s, "controller", "plan_ms", "mean"), workload_hash=d["result"]["workload_hash"],
                             rate_req_s=d["result"].get("rate_req_s"), gpu=d.get("gpu"), host=anon_host(d.get("host")), code_hash=d.get("code_hash"),
                             evidence=f"blocks/{bid}.json"))
    return rows


def metric_rows(rows, model_rev, baseline_of):
    out = []
    for r in rows:
        base = baseline_of(r)
        for metric, unit, val, n in (("elapsed", "s", r["elapsed_s"], 1), ("output_tokens_per_s", "tok/s", r["out_tok_s"], 1),
                                     ("itl_p99", "ms", r["itl_p99"], r["itl_n"]), ("itl_p95", "ms", r["itl_p95"], r["itl_n"]),
                                     ("e2e_p95", "ms", r["e2e_p95"], r["e2e_n"]), ("imbalance_mean", "max/mean", r["imbalance_mean"], None),
                                     ("dispatch_bytes", "bytes", r["dispatch_bytes"], None), ("energy_per_token", "J/tok", r["j_per_tok"], None)):
            out.append(dict(run_id=f"{r['set']}/{r['arm']}", pair_id=r["set"], scope=r["scope"], model_revision=model_rev, baseline=base,
                            policy=r["arm"], workload=r["scenario"], phase="serving", offered_load=r["rate_req_s"] or "fixed", metric=metric,
                            unit=unit, count=n, mean="", p50="", p90="", p95="", p99="", value=val, ci_low="", ci_high="",
                            status="measured" if val is not None else "unavailable", reason="" if val is not None else "not captured",
                            evidence_path=r["evidence"]))
    return out


def anon_host(h):
    """Stable anonymous node label: keeps same-node grouping, drops cluster host names from public tables."""
    import hashlib
    return None if not h else "node-" + hashlib.sha256(h.encode()).hexdigest()[:6]


def poisson_upper(k: int, conf: float = 0.95) -> float:
    """Exact (Garwood) two-sided upper bound for a Poisson count, by bisection on the CDF."""
    import math
    def cdf(lam):
        term, tot = math.exp(-lam), math.exp(-lam)
        for i in range(1, k + 1):
            term *= lam / i
            tot += term
        return tot
    lo, hi = float(k), float(k) + 10 * (k + 1) ** 0.5 + 10
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > (1 - conf) / 2 else (lo, mid)
    return hi


def equivalence_verdict(ag: dict, stock_expected: bool = True) -> dict:
    """Correctness relative to the measured bf16 noise floor (revision made before any performance data).

    The floor is the same EP model on the same tokens, batched vs one sequence at a time. A comparison passes
    when its non-tie top-1 flips stay within the exact Poisson 95% upper bound of the floor's count and its
    mean KL is at most twice the floor's. A missing stock reference is 'unverified', never a pass."""
    floor = ag.get("noise_floor_primary_batch1_vs_batched")
    if floor is None:
        return dict(correct=False, reason="no noise floor measured")
    bound = poisson_upper(floor["top1_disagree_nontie"])
    checks = {}
    for k, v in ag.items():
        if k.endswith("_vs_ep_primary") or k == "ep_primary_vs_stock_hf":
            checks[k] = dict(flips=v["top1_disagree_nontie"], flip_bound=round(bound, 2), kl_mean=v["kl_mean"],
                             kl_bound=2 * floor["kl_mean"],
                             ok=v["top1_disagree_nontie"] <= bound and v["kl_mean"] <= 2 * floor["kl_mean"])
    stock = "ep_primary_vs_stock_hf" in checks
    ok = all(c["ok"] for c in checks.values()) and (stock or not stock_expected)
    reason = "within noise floor" if ok else ("stock reference missing: unverified" if not stock and stock_expected
                                              else "exceeds noise floor: " + ", ".join(k for k, c in checks.items() if not c["ok"]))
    return dict(correct=ok, reason=reason, floor=dict(flips=floor["top1_disagree_nontie"], kl_mean=floor["kl_mean"], n=floor["n"]),
                checks=checks)


QUALITY_TASKS = ("mmlu", "hellaswag", "gsm8k", "wikitext2")


def merge_quality(parts):
    """Merge per-task quality blocks (each one job) into one record; complete only if every task is ok."""
    ok = [b for b in parts if b.get("status") == "ok"]
    if not ok:
        return None
    out = dict(per_arm={}, paired={}, margins=ok[0]["result"]["margins"], verdict={}, blocks=[b["block_id"] for b in ok])
    for b in ok:
        r = b["result"]
        for arm, d in r["per_arm"].items():
            out["per_arm"].setdefault(arm, {}).update(d)
        out["paired"].update(r["paired"])
        out["verdict"].update(r["verdict"])
    have = {t for b in ok for t in b["block"].get("tasks", {})}
    out["missing_tasks"] = [t for t in QUALITY_TASKS if t not in have]
    out["complete"] = not out["missing_tasks"]
    return out


SEALED_CLASSES = ("fixed", "stable", "shift")
SEALED_SETS_PER_CLASS = 10   # predeclared: 10 independent sealed sets per class (plans.qwen_plan seeds_test)
GATE_COLS = "pair_id,workload,baseline_time,candidate_time,baseline_p95,candidate_p95,baseline_p99,candidate_p99,correct,quality_ok,memory_ok,samples_ok".split(",")


def finite_pos(x) -> bool:
    """True only for a real, finite, strictly positive number (rejects None, bool, NaN, inf, 0, strings)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def flag(x) -> int:
    """Explicit 0/1 flag. Python's `and` returns its last operand, so flags are always built through bool()."""
    return 1 if bool(x) else 0


def pairs_for_gate(blocks, quality_ok, correct):
    """Return (rows, excluded). Each excluded sealed pair carries a reason, so no observation disappears silently."""
    rows, excluded = [], []
    for bid, d in sorted(blocks.items()):
        if not bid.startswith("w5-P-"):
            continue
        if d.get("status") != "ok":
            excluded.append(dict(pair_id=bid, reason=f"block status {d.get('status')}"))
            continue
        a = d["result"].get("arms", {})
        if "baseline" not in a or "candidate" not in a:
            excluded.append(dict(pair_id=bid, reason="baseline or candidate arm missing"))
            continue
        if d["result"].get("incomplete"):
            excluded.append(dict(pair_id=bid, reason="serving run incomplete (stopped early)"))
            continue
        b, c = a["baseline"], a["candidate"]
        sc = d["block"]["scenario"]
        tb, tc = (b.get("elapsed_s"), c.get("elapsed_s")) if sc == "fixed" else (b.get("e2e", {}).get("mean"), c.get("e2e", {}).get("mean"))
        bi, ci = b.get("itl") or {}, c.get("itl") or {}
        vals = dict(baseline_time=tb, candidate_time=tc, baseline_p95=bi.get("p95"), candidate_p95=ci.get("p95"),
                    baseline_p99=bi.get("p99"), candidate_p99=ci.get("p99"))
        bad = [k for k, v in vals.items() if not finite_pos(v)]
        if bad:
            excluded.append(dict(pair_id=bid, reason="missing or invalid timing: " + ",".join(bad)))
            continue
        mem_ok = flag(max(b.get("peak_mem_bytes") or 0, c.get("peak_mem_bytes") or 0) > 0 and not b.get("truncated") and not c.get("truncated"))
        counts = [bi.get("count"), ci.get("count")]
        n_ok = flag(all(isinstance(n, int) and not isinstance(n, bool) for n in counts) and min(counts) >= MIN_TAIL_EVENTS)
        rows.append(dict(pair_id=bid, workload=sc, **vals, correct=flag(correct), quality_ok=flag(quality_ok), memory_ok=mem_ok, samples_ok=n_ok))
    return rows, excluded


def gate_decision(rows, excluded, quality, correct_verdict, run_gate):
    """Primary predeclared gate on all sealed pairs, or an explicit pending/incomplete status.

    run_gate(rows) -> dict runs lab/gate.py on a CSV of rows. Never truncates the primary comparison; a balanced
    subset (secondary analysis) is reported separately when classes are unequal."""
    by = {c: [r for r in rows if r["workload"] == c] for c in SEALED_CLASSES}
    counts = {c: len(v) for c, v in by.items()}
    out = dict(primary_comparison="all sealed pairs, classes " + "/".join(SEALED_CLASSES) + f", {SEALED_SETS_PER_CLASS} each",
               counts=counts, expected_per_class=SEALED_SETS_PER_CLASS, excluded=excluded,
               correctness=correct_verdict, quality_complete=bool(quality and quality.get("complete")),
               quality_missing=(quality or {}).get("missing_tasks", ["all"]) if not (quality and quality.get("complete")) else [])
    bad_flags = [r["pair_id"] for r in rows for k in GATE_COLS[-4:] if r[k] not in (0, 1)]
    if bad_flags:
        out.update(status="error", reason="invalid flags in " + ",".join(sorted(set(bad_flags))))
        return out
    missing = {c: SEALED_SETS_PER_CLASS - n for c, n in counts.items() if n < SEALED_SETS_PER_CLASS}
    if missing or excluded:
        out.update(status="incomplete" if excluded else "pending",
                   reason=("sealed pairs missing: " + ", ".join(f"{c} {SEALED_SETS_PER_CLASS - m}/{SEALED_SETS_PER_CLASS}" for c, m in missing.items())
                           if missing else "") + (f"; {len(excluded)} pairs excluded" if excluded else ""))
        k = min(counts.values()) if counts else 0
        if k >= 1 and len(set(counts.values())) > 1:
            out["secondary_balanced_subset"] = dict(note="secondary analysis only: every class truncated to the smallest count, ordered by seed",
                                                    per_class=k, dropped=[r["pair_id"] for c, v in by.items() for r in v[k:]])
        return out
    if not out["quality_complete"]:
        out.update(status="pending", reason="final quality benchmarks incomplete: " + ",".join(out["quality_missing"]))
        return out
    res = run_gate([r for c in SEALED_CLASSES for r in by[c]])
    out.update(status="complete" if "result" in res else "error", **res)
    return out


def _sanitize(text: str) -> str:
    """Strip absolute paths from tool output before it is written to public summaries."""
    return re.sub(r"(/[^\s\"']+)+/(lab|expertflow)/", r"\2/", text or "")


def write_csv(path, rows, cols=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or (list(rows[0]) if rows else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def summarize_all(raw_root, out_root):
    raw_root, out_root = Path(raw_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for run_dir in sorted(p for p in raw_root.iterdir() if (p / "blocks").exists()):
        blocks = _blocks(run_dir)
        if not blocks:
            continue
        name = run_dir.name
        od = out_root / name
        od.mkdir(exist_ok=True)
        model = next((d.get("model") for d in blocks.values() if d.get("model")), {})
        gpu = next((d.get("gpu") for d in blocks.values() if d.get("gpu")), None)
        scope = "end-to-end serving (measured, single node)"
        rows = set_rows(blocks, scope)
        write_csv(od / "sets.csv", rows)
        fz = json.loads((run_dir / "frozen.json").read_text()) if (run_dir / "frozen.json").exists() else None
        base_of = lambda r: "baseline" if r["set"].startswith("w5-") else {"D": "hash", "M": "M-prefix", "J": "J-static-hash"}.get(r["stage"], "")
        write_csv(od / "metrics.csv", metric_rows(rows, model.get("revision"), base_of),
                  "run_id,pair_id,scope,model_revision,baseline,policy,workload,phase,offered_load,metric,unit,count,mean,p50,p90,p95,p99,value,ci_low,ci_high,status,reason,evidence_path".split(","))
        eq = blocks.get("w1-equivalence") or blocks.get("x1-equivalence")
        correct = False
        eq_verdict = dict(correct=False, reason="equivalence block missing")
        if eq and eq["status"] == "ok":
            ag = eq["result"]["agreement"]
            gen = eq["result"]["generation"]
            verdict = equivalence_verdict(ag, eq["block"].get("stock_reference", True))
            correct = verdict["correct"]
            eq_verdict = verdict
            (od / "equivalence.json").write_text(json.dumps(dict(eq["result"], verdict=verdict), indent=1))
        qf = merge_quality([b for k, b in sorted(blocks.items()) if k.startswith("w5-quality-final")])
        quality_ok = False
        if qf:
            v = qf["verdict"]
            quality_ok = qf["complete"] and all(x == "noninferior" for k, x in v.items() if not k.startswith("humaneval"))
            (od / "quality.json").write_text(json.dumps(qf, indent=1))
        qd = blocks.get("w3-quality-dev")
        if qd and qd["status"] == "ok":
            (od / "quality_dev.json").write_text(json.dumps({k: qd["result"][k] for k in ("per_arm", "paired", "margins", "verdict")}, indent=1))
        cal = blocks.get("w2-calibrate") or blocks.get("x2-calibrate")
        if cal and cal["status"] == "ok":
            (od / "calibration.json").write_text(json.dumps({k: v for k, v in cal["result"].items()}, indent=1, default=str))
        if fz:
            (od / "frozen.json").write_text(json.dumps(fz, indent=1))
        pairs, excluded = pairs_for_gate(blocks, quality_ok, correct)
        gate = None
        if pairs or excluded:
            def run_gate(rows_):
                write_csv(od / "pairs.csv", rows_, GATE_COLS)
                gate_py = Path(__file__).resolve().parent.parent / "lab" / "gate.py"
                r = subprocess.run([sys.executable, str(gate_py), str(od / "pairs.csv")], capture_output=True, text=True)
                res = dict(returncode=r.returncode, stderr=_sanitize(r.stderr)[-1000:])
                try:
                    res["result"] = json.loads(r.stdout)
                except Exception:
                    pass
                return res
            write_csv(od / "pairs.csv", pairs, GATE_COLS)   # all valid sealed pairs, whatever the gate status
            gate = gate_decision(pairs, excluded, qf, eq_verdict, run_gate)
            (od / "gate.json").write_text(json.dumps(gate, indent=1))
        ctl = []
        for bid, d in blocks.items():
            if d["block"].get("type") != "set" or d["status"] != "ok":
                continue
            for arm, s in d["result"]["arms"].items():
                for dec in s.get("controller_log") or []:
                    for x in dec["layers"]:
                        ctl.append(dict(set=bid, arm=arm, step=dec["step"], plan_ms=dec["plan_ms"], layer=x["layer"], applied=x.get("applied"),
                                        copies=x.get("copies"), bytes=x.get("bytes_in"), stage_ms=x.get("stage_ms"), ok=x.get("ok")))
        if ctl:
            write_csv(od / "controller.csv", ctl)
        summary[name] = dict(blocks=len(blocks), ok=sum(d["status"] == "ok" for d in blocks.values()), sets=len({r["set"] for r in rows}),
                             gpu=gpu, model=model, correct=correct, quality_ok=quality_ok, gate=(gate or {}).get("result"), gate_status=(gate or {}).get("status"))
    (out_root / "index.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    return summary


if __name__ == "__main__":
    summarize_all(sys.argv[1], sys.argv[2])
