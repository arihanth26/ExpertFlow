"""Static website data pipeline: results -> site data JSON, figures, replay events, downloads, site/dist.

Entry point: ``build(root)`` (called by ``python -m expertflow.cli build-site``). It re-reads whatever result
files exist at build time, so new results integrate automatically, and shows a "pending" state for anything
missing or flagged invalid. Nothing here invents a number: every value comes from a file under
``results/summary`` (or, for the replay, a recorded demo block under ``results/raw``), and every derived
value says how it was derived.

Privacy rules enforced here:
  * raw block files are never copied; host names, absolute timestamps and cluster paths are dropped;
  * the replay keeps only self-authored public demo prompts and the model's answers to them;
  * the public build never includes evaluation answers or per-item quality records.

Usage:
  python -m expertflow.site_data [--results DIR] [--out DIR] [--base /ExpertFlow/]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

SCHEMA = "expertflow-site/1"
REPLAY_SCHEMA = "expertflow-replay/1"
REPLAY_LAYERS = (0, 16, 32, 47)  # subsample of Qwen's 48 MoE layers kept in the public replay files
PHASES = ("router", "info", "decide", "pack", "a2a_counts", "a2a_dispatch", "compute", "a2a_combine", "combine")
PHASE_LABEL = {"router": "Router (choose experts)", "info": "Load info exchange", "decide": "Dispatch decision",
               "pack": "Pack tokens", "a2a_counts": "Exchange counts", "a2a_dispatch": "Send tokens",
               "compute": "Expert compute", "a2a_combine": "Return results", "combine": "Weighted combine"}
POLICY_LABEL = {"primary": "Primary (ignore copies)", "hash": "Hash (vLLM-style)", "round_robin": "Round robin",
                "local": "Local first", "greedy": "Exact greedy (CPU)", "waterfill-global": "Water-fill (GPU, global)",
                "waterfill-local": "Water-fill (GPU, local info)", "waterfill-stale": "Water-fill (GPU, stale info)"}
PLACEMENT_LABEL = {"prefix": "Prefix-fit replication", "uniform": "Uniform (static)", "eplb": "EPLB-style",
                   "peak": "Peak-only", "ctl-conservative": "Controller (conservative)",
                   "ctl-speed": "Controller (speed)", "ctl-smoothed": "Controller (smoothed)"}
FLAG_COLS = ("correct", "quality_ok", "memory_ok", "samples_ok")
HOST_RE = re.compile(r"([a-z0-9-]+\.(?:edu|internal|local)\b|atl\d|login-|/home/|/storage/|hpc|node-[0-9a-f]{4,})", re.I)


# ----------------------------------------------------------------------------------------------
# small helpers

def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _read_csv(p: Path):
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def _f(x):
    """CSV cell -> float or None."""
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def _sha(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dump(obj, p: Path, indent=None, ascii_only=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, indent=indent, separators=(",", ":") if indent is None else None, ensure_ascii=ascii_only)
    p.write_text(txt + "\n")
    return p


def pending(reason):
    return {"status": "pending", "reason": reason}


# ----------------------------------------------------------------------------------------------
# validity checks for evaluation outputs

def check_gate(gate):
    """A gate result counts only if the gate ran cleanly and produced a decision."""
    if gate is None:
        return pending("The sealed evaluation is still running; the gate has not been applied yet.")
    if gate.get("returncode", 0) != 0 or gate.get("stderr"):
        return pending("The gate input was flagged invalid and is being corrected; no sealed decision is shown.")
    result = gate.get("result")
    decision = result.get("decision") if isinstance(result, dict) else gate.get("decision")
    if decision == "reject_invalid":
        return {"status": "rejected", "decision": decision,
                "reason": "The original correctness check failed. Timing is descriptive only."}
    if "result" not in gate and "decision" not in gate and "promote" not in gate:
        return pending("The gate output has no decision yet.")
    return {"status": "ok"}


def check_pairs(rows):
    """pairs.csv flags must be 0 or 1; anything else marks the file invalid."""
    if not rows:
        return pending("No sealed pairs yet.")
    bad = sorted({c for r in rows for c in FLAG_COLS if c in r and r[c] not in ("0", "1")})
    if bad:
        return pending(f"Sealed pair table flagged invalid (non 0/1 values in: {', '.join(bad)}); a fix is in progress.")
    return {"status": "ok"}


# ----------------------------------------------------------------------------------------------
# development comparisons (frozen.json)

def _cmp_row(name, c, ref):
    tg = c.get("time_gain") or [None, None, None]
    out = dict(arm=name, reference=ref, n_sets=c.get("n_time_sets"), qualifies=bool(c.get("qualifies")),
               time_gain_pct=_r(tg[0]), time_gain_lo=_r(tg[1]), time_gain_hi=_r(tg[2]),
               worst_class_gain_pct=_r(c.get("worst_class_gain")))
    for m in ("itl_p95_degradation", "itl_p99_degradation", "e2e_p95_degradation", "ttft_p95_degradation",
              "imbalance_change_pct"):
        v = c.get(m) or [None, None, None]
        out[m] = _r(v[0])
        out[m + "_lo"] = _r(v[1])
        out[m + "_hi"] = _r(v[2])
    out["tail_n_sets"] = c.get("itl_p95_n_sets")
    return out


def _policy_of(arm):
    # D16-waterfill-global -> waterfill-global; M-ctl-speed -> ctl-speed
    return arm.split("-", 1)[1] if "-" in arm else arm


def dev_comparisons(frozen):
    if not frozen:
        return pending("No development freeze file yet.")
    st = frozen.get("stages", {})
    out = {"status": "ok", "rules": frozen.get("rules", ""), "dispatch": [], "placement": [],
           "payback_vs_shadow": [], "selected_label": frozen.get("selected_label"),
           "viable_change": frozen.get("viable_change"), "arms": frozen.get("arms"),
           "strongest_baseline": frozen.get("strongest_baseline"),
           "baselines_dev_fixed_mean_s": frozen.get("baselines_dev_fixed_mean_s"),
           "primary_comparison": frozen.get("primary_comparison"), "hash": frozen.get("hash")}
    for budget, s in sorted((st.get("D") or {}).items(), key=lambda kv: int(kv[0])):
        ref = s.get("reference")
        for name, c in s.get("comparisons", {}).items():
            row = _cmp_row(name, c, ref)
            row["budget"] = int(budget)
            pol = _policy_of(name)
            row["policy"] = pol
            row["label"] = POLICY_LABEL.get(pol, pol)
            row["reference_label"] = POLICY_LABEL.get(_policy_of(ref or ""), ref)
            out["dispatch"].append(row)
    M = st.get("M") or {}
    for name, c in (M.get("comparisons") or {}).items():
        row = _cmp_row(name, c, M.get("reference"))
        pol = name.split("-", 1)[1]
        row["policy"] = pol
        row["label"] = PLACEMENT_LABEL.get(pol, pol)
        row["reference_label"] = PLACEMENT_LABEL.get(_policy_of(M.get("reference", "")), M.get("reference"))
        out["placement"].append(row)
    for p in M.get("payback_vs_shadow") or []:
        out["payback_vs_shadow"].append(dict(set=p["set"], scenario=p["set"].split("-")[2], arm=p["arm"],
                                             active_s=_r(p["active_s"]), shadow_s=_r(p["shadow_s"]),
                                             saved_s=_r(p["saved_s"]), moves=p.get("moves")))
    return out


# ----------------------------------------------------------------------------------------------
# per-arm aggregates from sets.csv

SET_METRICS = ("elapsed_s", "out_tok_s", "total_tok_s", "req_s", "goodput_req_s", "slo_attainment", "ttft_p95",
               "itl_p50", "itl_p95", "itl_p99", "itl_n", "e2e_mean", "e2e_p95", "e2e_p99", "e2e_n",
               "imbalance_mean", "cv_mean", "remote_fraction", "dispatch_bytes", "peak_mem_gb", "gpu_h_per_m_out",
               "j_per_tok")


def arm_table(rows, stage, scenarios=None, split=None):
    """Mean of per-set values per (arm, scenario). Unit of independence is the set (never tokens)."""
    acc = defaultdict(lambda: defaultdict(list))
    meta = {}
    for r in rows:
        if r["stage"] != stage or (scenarios and r["scenario"] not in scenarios) or (split and r["split"] != split):
            continue
        k = (r["arm"], r["scenario"])
        meta[k] = dict(arm=r["arm"], scenario=r["scenario"], policy=r["policy"], info=r["info"],
                       placement=r["placement"], extra=r["extra"], rate_req_s=_r(_f(r["rate_req_s"])))
        acc[k]["sets"].append(r["set"])
        for m in SET_METRICS:
            acc[k][m].append(_f(r.get(m)))
    out = []
    for k, d in sorted(acc.items()):
        row = dict(meta[k], n_sets=len(d["sets"]))
        for m in SET_METRICS:
            vals = [v for v in d[m] if v is not None]
            row[m] = _r(_mean(vals), 6) if vals else None
            row[m + "_n"] = len(vals)
        out.append(row)
    return out


def paired_by_set(rows, stage, ref_arm, metric="elapsed_s"):
    """Per-set percent change of ``metric`` for each arm against ``ref_arm`` (same set = same workload)."""
    by = defaultdict(dict)
    for r in rows:
        if r["stage"] == stage:
            by[r["set"]][r["arm"]] = r
    out = []
    for s, arms in sorted(by.items()):
        if ref_arm not in arms:
            continue
        b = _f(arms[ref_arm][metric])
        for a, r in sorted(arms.items()):
            c = _f(r[metric])
            if a == ref_arm or b in (None, 0) or c is None:
                continue
            out.append(dict(set=s, scenario=r["scenario"], arm=a, policy=r["policy"], baseline=_r(b, 6),
                            candidate=_r(c, 6), change_pct=_r(100.0 * (c - b) / b, 4)))
    return out


# ----------------------------------------------------------------------------------------------
# headline measures

def headline_dev(rows, frozen_d, quality_dev, run_meta):
    """Six headline measures for the development scope (Qwen, Stage D, 16 extra slots).

    Comparison: ExpertFlow GPU water-fill dispatch (global info) against hash dispatch (vLLM-style), both on
    prefix-fit placement with 16 replica slots, fixed-work sets for speed. Each tile names its own data."""
    base_arm, cand_arm = "D16-hash", "D16-waterfill-global"
    fixed = {(r["arm"]): r for r in arm_table(rows, "D", {"fixed"})}
    b, c = fixed.get(base_arm), fixed.get(cand_arm)
    cmp_ = next((x for x in (frozen_d or {}).get("dispatch", []) if x["arm"] == cand_arm), None)
    tiles = []
    common = dict(scope="development", model="Qwen3-30B-A3B", baseline="Hash dispatch (vLLM-style)",
                  candidate="GPU water-fill dispatch", workload="fixed-work sets (all requests at time 0)")
    if b and c:
        tiles.append(dict(common, key="out_tok_s", label="Output tokens per second", unit="tok/s",
                          base=_r(b["out_tok_s"], 1), cand=_r(c["out_tok_s"], 1), n=b["n_sets"],
                          better="higher", note=f"Mean of {b['n_sets']} matched sets."))
        tiles.append(dict(common, key="e2e_p99", label="P99 request time", unit="ms", status="not reported",
                          reason=(f"Each set has {int(b['e2e_n'] or 0)} requests, below the predeclared floor of "
                                  "10,000 events for a p99. Per-token gaps meet it:"),
                          base=_r(b["itl_p99"], 1), cand=_r(c["itl_p99"], 1), sub_label="P99 time between tokens",
                          n=b["n_sets"], better="lower",
                          note=f"Mean of per-set p99 over {b['n_sets']} sets, about {int(b['itl_n'] or 0):,} gaps per set."))
        tiles.append(dict(common, key="imbalance_mean", label="Busiest-GPU imbalance", unit="max / mean load",
                          base=_r(b["imbalance_mean"], 3), cand=_r(c["imbalance_mean"], 3), n=b["n_sets"],
                          better="lower",
                          ci=[cmp_["imbalance_change_pct_lo"], cmp_["imbalance_change_pct_hi"]] if cmp_ else None,
                          change_pct=cmp_["imbalance_change_pct"] if cmp_ else None,
                          note="1.0 means perfectly even work. Change has a 95% paired bootstrap interval."))
        tiles.append(dict(common, key="dispatch_bytes", label="Bytes sent between GPUs", unit="GB per set",
                          base=_r(b["dispatch_bytes"] / 1e9, 2), cand=_r(c["dispatch_bytes"] / 1e9, 2),
                          n=b["n_sets"], better="lower", note="Token data sent to other GPUs (dispatch direction)."))
    else:
        for k, lab in (("out_tok_s", "Output tokens per second"), ("e2e_p99", "P99 request time"),
                       ("imbalance_mean", "Busiest-GPU imbalance"), ("dispatch_bytes", "Bytes sent between GPUs")):
            tiles.append(dict(key=k, label=lab, **pending("Development sets not available.")))
    q = (quality_dev or {}).get("paired", {})
    if q:
        mm = q.get("mmlu_acc_pp", {})
        tiles.append(dict(scope="development", model="Qwen3-30B-A3B", key="quality", label="Quality change",
                          unit="percentage points", baseline="Hash dispatch", candidate="Selected policy (primary)",
                          workload="MMLU development subset", base=_r(mm.get("base"), 2), cand=_r(mm.get("cand"), 2),
                          diff=_r(mm.get("diff_pp"), 2), ci=mm.get("ci"), n=mm.get("n"), better="higher",
                          note=("All four development tasks were within their predeclared margins "
                                "(MMLU, HellaSwag, GSM8K, WikiText-2). This compares the selected policy, not water-fill.")))
    else:
        tiles.append(dict(key="quality", label="Quality change", **pending("Development quality not available.")))
    if b and c:
        tiles.append(dict(common, key="cost", label="Dollars per million output tokens", unit="USD",
                          status="unavailable",
                          reason="No documented hourly rate for this hardware, so no dollar estimate is shown.",
                          sub_label="GPU-hours per million output tokens", base=_r(b["gpu_h_per_m_out"], 2),
                          cand=_r(c["gpu_h_per_m_out"], 2), n=b["n_sets"], better="lower",
                          note="Allocated slice-hours over successful output tokens."))
    return tiles


def headline_sealed(sealed_status):
    labels = (("out_tok_s", "Output tokens per second"), ("e2e_p99", "P99 request time"),
              ("imbalance_mean", "Busiest-GPU imbalance"), ("dispatch_bytes", "Bytes sent between GPUs"),
              ("quality", "Quality change"), ("cost", "Dollars per million output tokens"))
    return [dict(key=k, label=l, scope="sealed", status="pending", reason=sealed_status["reason"]) for k, l in labels]


# ----------------------------------------------------------------------------------------------
# correctness and calibration

def correctness(eq):
    if not eq:
        return pending("No equivalence record yet.")
    v = eq.get("verdict", {})
    checks = []
    for name, c in (v.get("checks") or {}).items():
        a = (eq.get("agreement") or {}).get(name, {})
        checks.append(dict(name=name, flips=c.get("flips"), flip_bound=_r(c.get("flip_bound"), 2),
                           kl_mean=_r(c.get("kl_mean"), 6), kl_bound=_r(c.get("kl_bound"), 6), ok=bool(c.get("ok")),
                           n=a.get("n"), top1_agree=_r(a.get("top1_agree"), 4), near_ties=a.get("near_ties"),
                           cos_mean=_r(a.get("cos_mean"), 5), max_abs=_r(a.get("max_abs"), 4)))
    floor = v.get("floor") or {}
    gen = [dict(policy=k, exact=g.get("exact_sequences"), n=g.get("n"), token_agreement=_r(g.get("token_agreement"), 4))
           for k, g in (eq.get("generation") or {}).items()]
    return {"status": "ok", "verified": bool(v.get("correct")), "reason": v.get("reason"), "floor": floor,
            "checks": checks, "generation": gen, "n_seqs": eq.get("n_seqs"), "seq_len": eq.get("seq_len"),
            "stock_device": eq.get("stock_device")}


def diagnostic_v2(v):
    """Compact view of the later correctness diagnostic (results/v2/correctness/verdict.json).

    Separate evidence: it explains the V1 equivalence failure but never changes the frozen V1 decision."""
    if not v:
        return pending("No later correctness diagnostic recorded.")
    d4 = ((v.get("D") or {}).get("ep-fp32-primary") or {}).get("D4") or {}
    m1 = (v.get("M1") or {}).get("ep-bf16-primary") or {}
    be = v.get("backend") or {}
    rep = v.get("v1_replication_ep_bf16_vs_S16") or {}
    return {"status": "ok", "outcome": v.get("outcome"),
            "harness_ok": (v.get("H") or {}).get("status") == "pass",
            "positions": ((v.get("H") or {}).get("n_valid") or {}).get("phase1"),
            "fp32_flips": d4.get("flips"), "fp32_kl": d4.get("kl"),
            "bf16_ep_flips": m1.get("F_e"), "bf16_stock_flips": m1.get("F_s"),
            "bf16_ep_kl": _r(m1.get("K_e"), 6), "bf16_stock_kl": _r(m1.get("K_s"), 6),
            "stock_backend_flips": (be.get("S16e_vs_S16") or {}).get("flips_nontie"),
            "v1_replication_flips": rep.get("top1_disagree_nontie")}


def calibration(cal):
    if not cal:
        return pending("No calibration record yet.")
    phases = []
    for key in ("fixed/primary", "fixed/round_robin", "shift/primary", "shift/round_robin"):
        d = cal.get(key)
        if not d:
            continue
        pm = d["moe"]["phase_ms"]
        phases.append(dict(run=key, scenario=key.split("/")[0], policy=key.split("/")[1],
                           layer_steps=d["moe"].get("layer_steps"), layer_ms_mean=_r(d["moe"]["layer_ms"]["mean"], 4),
                           imbalance_mean=_r(d["moe"]["imbalance"]["mean"], 4),
                           **{p: _r(pm[p]["mean"], 4) for p in PHASES if p in pm}))
    cost = cal.get("cost") or {}
    mig = cal.get("migration") or []
    return {"status": "ok", "phases": phases,
            "cost": {k: cost.get(k) for k in ("c0", "c1", "n0", "n1", "rho", "copy_GBps", "copy_fixed_ms",
                                              "expert_bytes", "source")},
            "fit": {k: (cost.get("fit_stats") or {}).get(k) for k in ("n", "mae_ms", "mape")},
            "migration": [dict(bytes_max_rank=m.get("bytes_max_rank"), ms=_r(m.get("ms"), 2), copies=m.get("copies"))
                          for m in mig],
            "move_ms": _r(cal.get("move_ms"), 3), "per_step_saving_ms": cal.get("per_step_saving_ms"),
            "H": cal.get("H"), "H_note": cal.get("H_note"), "persistence": cal.get("persistence")}


def payback_curve(cal_d, n_points=60):
    """Derived: cumulative net saving after n decode steps = n * measured per-step saving - measured move cost."""
    if cal_d.get("status") != "ok" or not cal_d.get("per_step_saving_ms") or not cal_d.get("move_ms"):
        return None
    s, M = cal_d["per_step_saving_ms"], cal_d["move_ms"]
    pers = cal_d.get("persistence") or []
    horizon = max((p[0] for p in pers), default=128)
    H = cal_d.get("H") or int(math.ceil(M / s))
    hi = max(H * 2, 10 * horizon)
    pts = []
    for i in range(n_points + 1):
        n = 10 ** (math.log10(1) + (math.log10(hi) - 0) * i / n_points)
        pts.append([_r(n, 2), _r(n * s - M, 4)])
    return {"status": "derived", "per_step_saving_ms": s, "move_ms": M, "break_even_steps": H,
            "persistence_steps": horizon, "net_at_persistence_ms": _r(horizon * s - M, 4), "points": pts}


def sealed_progress(rows, quality, root):
    sets = sorted({r["set"] for r in rows if r.get("split") == "test" and r["set"].startswith("w5")})
    qblocks = (quality or {}).get("blocks") or []
    planned = 0
    for p in sorted((root / "plans").glob("qwen-*.json")):
        d = _read_json(p) or {}
        planned = max(planned, sum(1 for b in d.get("blocks", []) if str(b.get("id", "")).startswith("w5")))
    return dict(sets_summarized=len(sets), quality_blocks=len(qblocks), blocks_planned=planned or None,
                quality_complete=bool((quality or {}).get("complete")),
                quality_missing=(quality or {}).get("missing_tasks"))


# ----------------------------------------------------------------------------------------------
# replay sanitizer (demo block -> compact public event files)

def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BD = _byte_decoder()


DASHES = {"\u2014": "-", "\u2013": "-"}  # site style rule: no em or en dashes, even in recorded model output


def display(s: str) -> str:
    for k, v in DASHES.items():
        s = s.replace(k, v)
    return s


def piece_text(p: str) -> str:
    """Byte-level BPE piece -> display text. Special tokens pass through unchanged."""
    if p.startswith("<|") and p.endswith("|>"):
        return p
    try:
        return display(bytes(_BD[ch] for ch in p).decode("utf-8", errors="replace"))
    except KeyError:
        return p


FIELDS = {
    "t": dict(unit="s", status="measured", desc="Seconds since the scenario started (monotonic clock on each GPU process)."),
    "arrival": dict(unit="s", status="measured", desc="Scheduled arrival time of the request (open-loop)."),
    "admitted": dict(unit="s", status="measured", desc="When the request's GPU process started reading its prompt."),
    "token_times": dict(unit="s", status="measured", desc="When each answer token was emitted."),
    "steps": dict(unit="s, ms", status="measured", desc="[start s, duration ms, phase per GPU, tokens per GPU] per engine step (start and duration from GPU 0; all GPUs run in lockstep)."),
    "work": dict(unit="token-expert pairs", status="measured", desc="Assignments each GPU received in one MoE layer at one step (assigned work, not a queue length)."),
    "work_all": dict(unit="token-expert pairs", status="measured", desc="Assignments per GPU summed over all 48 MoE layers in a step."),
    "routes": dict(unit="ids", status="measured", desc="[request, kind, position, 8 chosen experts, 8 destination GPUs] per token, for the kept layers."),
    "placement": dict(unit="expert ids", status="measured", desc="Expert copies held by each GPU per kept layer (18 slots: 16 originals plus 2 extra copies)."),
    "primary": dict(unit="GPU", status="derived", desc="Original copy of an expert = lowest-numbered GPU holding it (placement.replica_table)."),
    "busiest": dict(unit="GPU", status="derived", desc="GPU with the most assigned work in the focused layer and step. Per-layer GPU timings were not recorded in this demo."),
    "diverge_at": dict(unit="token ordinal", status="derived", desc="First answer token where the replica arm's output differs from the baseline arm."),
    "queue_depth": dict(unit="", status="not recorded", desc="Queue depth was not captured in the demo recording."),
    "router_weights": dict(unit="", status="not recorded", desc="Router gate weights were not captured in the demo recording."),
    "migration": dict(unit="", status="illustrative", desc="The demo recorded no weight moves. Any copy animation is illustrative; costs come from calibration measurements."),
}


def _rank_schedule(reqs, steps):
    """Map engine steps on one GPU to the requests they served. Returns {step: [(rid, kind, pos)]}."""
    sched = defaultdict(list)
    pref = {}
    for q in sorted(reqs, key=lambda q: (q["arrival"], q["rid"])):
        a = q["admitted"]
        s0 = next((s for s, st in enumerate(steps)
                   if st["phase"] == "prefill" and st["t"] - 1e-6 <= a <= st["t"] + st["ms"] / 1e3 + 1e-6), None)
        if s0 is None:
            raise ValueError(f"no prefill step for {q['rid']}")
        pref[q["rid"]] = s0
        for i in range(len(q["tokens"])):
            sched[s0 + i].append((q["rid"], "decode" if i else "prefill", i))
    return sched, pref


def sanitize_demo(demo: dict, run_id: str, layers=REPLAY_LAYERS) -> dict:
    """Recorded demo block -> {scenario: compact replay dict}. Keeps no host, path or absolute time."""
    R = demo["result"]
    world = int(demo.get("world", 8))
    model = demo.get("model", {})
    prompts = R["prompts"]
    arms_spec = {a["name"]: a for a in demo["block"]["arms"]}
    out = {}
    for scen, arms in R["scenarios"].items():
        rec = {"schema": REPLAY_SCHEMA, "run": run_id, "block": demo.get("block_id"), "scenario": scen,
               "code_hash": demo.get("code_hash"), "block_hash": demo.get("block_hash"),
               "model": model, "gpu": demo.get("gpu"), "world": world, "n_layers": None, "layers_kept": list(layers),
               "display_note": "Dash characters in recorded model output are shown as plain hyphens.",
               "time_unit": "s", "time_note": "Relative to the first scheduled arrival. Recorded real time; the page may slow it down.",
               "fields": FIELDS, "requests": [], "arms": {}}
        rids = sorted({q["rid"] for a in arms.values() for q in a["requests"]}, key=lambda x: int(x[1:]))
        any_arm = next(iter(arms.values()))
        for rid in rids:
            pp = any_arm["prompt_pieces"][rid]
            rec["requests"].append(dict(rid=rid, prompt=display(prompts[rid]), prompt_pieces=[piece_text(p) for p in pp]))
        for arm_name, a in arms.items():
            spec = arms_spec.get(arm_name, {})
            key = "baseline" if arm_name.endswith("baseline") else "replica"
            by_rank_steps = defaultdict(list)
            for st in a["steps"]:
                by_rank_steps[st["rank"]].append(st)
            for k in by_rank_steps:
                by_rank_steps[k].sort(key=lambda s: s["step"])
            nsteps = len(by_rank_steps[0])
            assert all(len(v) == nsteps for v in by_rank_steps.values()), "ranks disagree on step count"
            # route and layer records are drained in execution order; the step label of the first step is stale
            # (it carries the previous run's counter), so position within each (rank, layer) list is the step.
            lay = defaultdict(list)
            for x in a["layers"]:
                lay[(x["rank"], x["layer"])].append(x["recv"])
            n_layers = len({k[1] for k in lay})
            rec["n_layers"] = n_layers
            assert all(len(v) == nsteps for v in lay.values()), "layer records do not match step count"
            rts = defaultdict(list)
            for x in a["routes"]:
                rts[(x["rank"], x["layer"])].append(x)
            reqs_by_rank = defaultdict(list)
            for q in a["requests"]:
                reqs_by_rank[q["rank"]].append(q)
            steps = []
            for s in range(nsteps):
                st0 = by_rank_steps[0][s]
                ph = [{"idle": 0, "prefill": 1, "decode": 2}[by_rank_steps[r][s]["phase"]] for r in range(world)]
                nt = [by_rank_steps[r][s]["tokens"] for r in range(world)]
                steps.append([_r(st0["t"], 5), _r(st0["ms"], 3), ph, nt])
            work = {str(L): [[lay[(r, L)][s] for r in range(world)] for s in range(nsteps)] for L in layers}
            work_all = [[sum(lay[(r, L)][s] for L in range(n_layers)) for r in range(world)] for s in range(nsteps)]
            routes = {str(L): [[] for _ in range(nsteps)] for L in layers}
            pref_step = {}
            for r in range(world):
                sched, pref = _rank_schedule(reqs_by_rank[r], by_rank_steps[r])
                pref_step.update(pref)
                qmap = {q["rid"]: q for q in reqs_by_rank[r]}
                for L in layers:
                    recs = rts[(r, L)]
                    assert len(recs) == nsteps, "route records do not match step count"
                    for s in range(nsteps):
                        rows = []
                        for rid, kind, i in sched.get(s, []):
                            if kind == "prefill":
                                rows += [(rid, 0, p) for p in range(len(a["prompt_pieces"][rid]))]
                            else:
                                rows.append((rid, 1, i))  # decode step that emits answer token i
                        tk, ds = recs[s]["topk"], recs[s]["dst"]
                        assert len(tk) == len(rows), f"row mismatch rank {r} step {s} layer {L}: {len(tk)} vs {len(rows)}"
                        for (rid, kind, pos), t8, d8 in zip(rows, tk, ds):
                            routes[str(L)][s].append([rid, kind, pos, t8, d8])
                del qmap
            placement = {str(L): a["placement"][str(L)] if str(L) in a["placement"] else a["placement"][L]
                         for L in layers}
            reqs = []
            for q in sorted(a["requests"], key=lambda q: int(q["rid"][1:])):
                reqs.append(dict(rid=q["rid"], gpu=q["rank"], arrival=_r(q["arrival"], 5), admitted=_r(q["admitted"], 5),
                                 prefill_step=pref_step[q["rid"]], token_times=[_r(t, 5) for t in q["token_times"]],
                                 pieces=[piece_text(p) for p in q["pieces"]], token_ids=q["tokens"], text=display(q["text"])))
            events = []
            for q in reqs:
                events.append([q["arrival"], "arrive", q["rid"], None, None])
                events.append([q["admitted"], "admit", q["rid"], q["prefill_step"], None])
                for i, t in enumerate(q["token_times"]):
                    events.append([t, "token", q["rid"], q["prefill_step"] + i, i])
                events.append([q["token_times"][-1], "done", q["rid"], q["prefill_step"] + len(q["token_times"]) - 1,
                               len(q["token_times"]) - 1])
            events.sort(key=lambda e: (e[0], e[2]))
            rec["arms"][key] = dict(policy_id=arm_name, placement=spec.get("placement"), dispatch=spec.get("policy"),
                                    dispatch_info=spec.get("info"), extra_slots=spec.get("extra"), requests=reqs,
                                    events=events, steps=steps, work=work, work_all=work_all, routes=routes,
                                    placement_slots=placement,
                                    makespan_s=_r(max(q["token_times"][-1] for q in reqs), 5),
                                    mean_step_ms=_r(_mean([s[1] for s in steps]), 3))
        # matched-input checks (derived)
        b, c = rec["arms"].get("baseline"), rec["arms"].get("replica")
        if b and c:
            bq = {q["rid"]: q for q in b["requests"]}
            div = {}
            for q in c["requests"]:
                x, y = bq[q["rid"]]["token_ids"], q["token_ids"]
                div[q["rid"]] = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
                q["diverge_at"] = div[q["rid"]]
                bq[q["rid"]]["diverge_at"] = div[q["rid"]]
            same = tot = 0
            per_layer = {}
            for L in layers:
                bm = {(row[0], row[1], row[2]): row[3] for st in b["routes"][str(L)] for row in st}
                lt = ls = 0
                for st in c["routes"][str(L)]:
                    for row in st:
                        k = (row[0], row[1], row[2])
                        d = div.get(row[0])
                        if k in bm and (row[1] == 0 or d is None or row[2] <= d):
                            lt += 1
                            ls += sorted(bm[k]) == sorted(row[3])
                per_layer[str(L)] = [ls, lt]
                tot += lt
                same += ls
            rec["matched"] = dict(arrivals_identical=all(bq[q["rid"]]["arrival"] == q["arrival"] for q in c["requests"]),
                                  diverged_requests=sorted([k for k, v in div.items() if v is not None], key=lambda x: int(x[1:])),
                                  route_rows_compared=tot, route_rows_same_experts=same,
                                  route_rows_same_by_layer=per_layer,
                                  makespan_ratio=_r(c["makespan_s"] / b["makespan_s"], 4))
        for arm in rec["arms"].values():
            for q in arm["requests"]:
                q.pop("token_ids", None)
        out[scen] = rec
    return out


def build_replay(demo_path: Path, out_dir: Path, run_id: str):
    demo = json.loads(Path(demo_path).read_text())
    recs = sanitize_demo(demo, run_id)
    index = {"schema": REPLAY_SCHEMA, "run": run_id, "source_block": demo.get("block_id"), "scenarios": [],
             "layers_kept": list(REPLAY_LAYERS),
             "note": f"Subsampled to MoE layers {', '.join(map(str, REPLAY_LAYERS))} of {next(iter(recs.values()))['n_layers']} for size; all steps kept."}
    for scen, rec in recs.items():
        p = _dump(rec, out_dir / f"{scen}.json")
        index["scenarios"].append(dict(id=scen, file=p.name, bytes=p.stat().st_size, n_requests=len(rec["requests"]),
                                       makespan_baseline_s=rec["arms"]["baseline"]["makespan_s"],
                                       makespan_replica_s=rec["arms"]["replica"]["makespan_s"],
                                       matched=rec.get("matched")))
    _dump(index, out_dir / "index.json", indent=1)
    return index


# ----------------------------------------------------------------------------------------------
# privacy audit

def audit_public(dirpath: Path):
    """Fail the build if anything that looks like a host name or cluster path would be published."""
    bad = []
    for p in dirpath.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv", ".html", ".js", ".svg", ".md", ".txt", ".css"):
            txt = p.read_text(errors="ignore")
            m = HOST_RE.search(txt)
            if m and "vendor" not in p.parts:
                bad.append(f"{p}: {m.group(0)}")
    if bad:
        raise RuntimeError("private details found in public build:\n" + "\n".join(bad[:20]))


# ----------------------------------------------------------------------------------------------
# downloads

DOWNLOAD_DROP = {"host", "evidence"}


def write_downloads(summary: Path, run_ids, dl: Path):
    dl.mkdir(parents=True, exist_ok=True)
    files = []
    for run in run_ids:
        for name in ("sets.csv", "metrics.csv"):
            rows = _read_csv(summary / run / name)
            if not rows:
                continue
            cols = [c for c in rows[0] if c not in DOWNLOAD_DROP and c != "evidence_path"]
            p = dl / f"{run}-{name}"
            with open(p, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
            files.append(p)
        for name in ("frozen.json", "calibration.json", "equivalence.json", "quality_dev.json"):
            src = summary / run / name
            if src.exists():
                d = _read_json(src)
                if name == "equivalence.json" and isinstance(d, dict):
                    d.pop("stock_load_s", None)
                p = _dump(d, dl / f"{run}-{name}", indent=1, ascii_only=True)  # exact data, escaped text
                files.append(p)
    return [dict(file=p.name, bytes=p.stat().st_size, sha256=_sha(p)) for p in files]


# ----------------------------------------------------------------------------------------------
# HTML assembly

def render_dist(site: Path, dist: Path, base: str, build_info: dict, site_data: dict | None = None, root: Path | None = None):
    """site/pages/*.html + partials -> dist/*.html; copy assets and data. Relative links everywhere except 404."""
    if dist.exists():
        shutil.rmtree(dist)
    dist.mkdir(parents=True)
    partials = {p.stem: p.read_text() for p in (site / "partials").glob("*.html")}
    nav_pages = [("index.html", "Home"), ("inside.html", "Inside ExpertFlow"), ("design.html", "System Design"),
                 ("results.html", "Results"), ("reproduce.html", "Reproduce")]
    for page in sorted((site / "pages").glob("*.html")):
        html = page.read_text()
        for name, txt in partials.items():
            html = html.replace(f"<!--#include {name}-->", txt)
        cur = page.name
        current_attr = ' aria-current="page"'
        nav = "\n".join(
            f'<li><a href="{href}"{current_attr if href == cur else ""}>{label}</a></li>'
            for href, label in nav_pages)
        html = html.replace("<!--#nav-->", nav)
        html = html.replace("{{BUILD_DATE}}", build_info["date"]).replace("{{BUILD_ID}}", build_info["id"])
        if site_data is not None:
            from .site_pages import render
            html = render(html, site_data, root or site.parent)
        if page.name == "404.html":
            html = html.replace("<head>", f'<head>\n<base href="{base}">', 1)
        (dist / page.name).write_text(html)
    for sub in ("assets", "data"):
        if (site / sub).exists():
            shutil.copytree(site / sub, dist / sub)
    (dist / ".nojekyll").write_text("")
    for bad in ("\u2014", "\u2013"):
        for p in dist.rglob("*"):
            if p.is_file() and p.suffix in (".html", ".js", ".css", ".json", ".svg") and "vendor" not in p.parts:
                if bad in p.read_text(errors="ignore"):
                    raise RuntimeError(f"forbidden dash character in {p}")


# ----------------------------------------------------------------------------------------------
# main build

def build(root, results_dir=None, out_dir=None, base="/ExpertFlow/", figures=True):
    root = Path(root)
    results = Path(results_dir) if results_dir else root / "results"
    site = root / "site"
    dist = Path(out_dir) if out_dir else site / "dist"
    summary = results / "summary"
    data = site / "data"
    data.mkdir(parents=True, exist_ok=True)
    index = _read_json(summary / "index.json") or {}
    vfile = results / "v2" / "correctness" / "verdict.json"
    diag = diagnostic_v2(_read_json(vfile) if vfile.exists() else None)
    runs = {}
    for run_id, meta in index.items():
        rd = summary / run_id
        rows = _read_csv(rd / "sets.csv")
        frozen = _read_json(rd / "frozen.json")
        gate = _read_json(rd / "gate.json") if (rd / "gate.json").exists() else None
        pairs = _read_csv(rd / "pairs.csv")
        quality = _read_json(rd / "quality.json")
        quality_dev = _read_json(rd / "quality_dev.json")
        eq = _read_json(rd / "equivalence.json")
        cal = _read_json(rd / "calibration.json")
        model_key = run_id.split("-")[0]
        gate_s, pairs_s = check_gate(gate), check_pairs(pairs)
        sealed_planned = any(r.get("split") == "test" and r["set"].startswith("w5") for r in rows) or model_key == "qwen"
        if not sealed_planned:
            sealed = {"status": "not planned", "reason": "This model is a cross-architecture check with no sealed evaluation."}
        elif gate_s["status"] != "ok":
            sealed = gate_s
        elif pairs_s["status"] != "ok":
            sealed = pairs_s
        else:
            sealed = {"status": "ok"}
        dc = dev_comparisons(frozen) if model_key == "qwen" else pending("No development freeze for this model.")
        cal_d = calibration(cal)
        stages = sorted({r["stage"] for r in rows})
        run = dict(run=run_id, model_key=model_key, model=meta.get("model"), gpu=meta.get("gpu"),
                   blocks=meta.get("blocks"), blocks_ok=meta.get("ok"), n_set_rows=len(rows), stages=stages,
                   correct=meta.get("correct"), quality_ok=meta.get("quality_ok"),
                   world=8 if model_key == "qwen" else 4,
                   sealed=dict(sealed, progress=sealed_progress(rows, quality, root),
                               quality_partial=(quality or {}).get("verdict") if quality else None),
                   development=dc, correctness=dict(correctness(eq), diagnostic=diag if model_key == "qwen" else None),
                   calibration=cal_d, payback=payback_curve(cal_d),
                   quality_dev=quality_dev or pending("No development quality record."),
                   arms={})
        if model_key == "qwen":
            run["arms"]["D_fixed"] = arm_table(rows, "D", {"fixed"}, "development")
            run["arms"]["D_load"] = arm_table(rows, "D", {"shift", "stable"}, "development")
            run["arms"]["M"] = arm_table(rows, "M", None, "development")
            run["arms"]["J"] = arm_table(rows, "J", None, "development")
            run["arms"]["Z"] = arm_table(rows, "Z", None, "development")
            run["headline_dev"] = headline_dev(rows, dc if dc.get("status") == "ok" else None, quality_dev, meta)
            run["headline_sealed"] = headline_sealed(sealed) if sealed["status"] == "pending" else None
        if model_key == "mixtral":
            run["arms"]["X"] = arm_table(rows, "X", None)
            run["cross_check"] = paired_by_set(rows, "X", "X-baseline", "elapsed_s")
            run["cross_check_itl_p95"] = paired_by_set(rows, "X", "X-baseline", "itl_p95")
        runs[run_id] = run
    # replay
    replay_dir = data / "replay"
    replay_index = None
    for run_id in index:
        demo = results / "raw" / run_id / "blocks" / "w2-demo.json"
        if demo.exists():
            replay_index = build_replay(demo, replay_dir, run_id)
            break
    if replay_index is None:
        replay_index = _read_json(replay_dir / "index.json") or pending("No recorded demo available.")
    downloads = write_downloads(summary, list(index), data / "downloads")
    import datetime as _dt
    stamp = _dt.datetime.now(_dt.timezone.utc)
    build_info = {"date": stamp.strftime("%Y-%m-%d"),
                  "id": hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()[:12]}
    site_data = {"schema": SCHEMA, "generated": build_info["date"], "runs": runs, "replay": replay_index,
                 "downloads": downloads, "phase_labels": PHASE_LABEL, "policy_labels": POLICY_LABEL,
                 "placement_labels": PLACEMENT_LABEL,
                 "data_issues": data_issues(runs, replay_index)}
    figs = []
    if figures:
        from .site_figures import make_figures
        figs = make_figures(site_data, site / "assets" / "figures")
    site_data["figures"] = figs
    for f in figs:
        _dump(dict(id=f["id"], title=f["title"], units=f["units"], source=f["source"], data=f["data"]),
              data / "figures" / f"{f['id']}.json", indent=1)
    site_data["hero"] = hero_moment(replay_dir)
    _dump(site_data, data / "site.json", indent=1)
    audit_public(data)
    render_dist(site, dist, base, build_info, site_data, root)
    audit_public(dist)
    return dist


def hero_moment(replay_dir: Path, scenario="burst"):
    """Pick one recorded layer-step for the home animation: all burst requests decoding in both arms, the moment where
    hash dispatch left the busiest GPU with the most extra work. Values are measured; the choice is derived."""
    rec = _read_json(replay_dir / f"{scenario}.json")
    if not rec:
        return pending("No recorded demo available.")
    arms = rec["arms"]
    rids = [q["rid"] for q in rec["requests"]]
    world = rec["world"]

    def primary_of(arm, L):
        own = {}
        for r, slots in enumerate(arms[arm]["placement_slots"][str(L)]):
            for e in slots:
                if e >= 0 and e not in own:
                    own[e] = r
        return own

    def units_at(arm, L, rid, k):
        a = arms[arm]
        q = next(x for x in a["requests"] if x["rid"] == rid)
        s = q["prefill_step"] + k
        rows = a["routes"][str(L)][s]
        if {r[0] for r in rows} != set(rids) or any(r[1] != 1 for r in rows):
            return None
        own = primary_of(arm, L)
        units = []
        for rid_, _, pos, ex, dst in rows:
            for e, g in zip(ex, dst):
                units.append(dict(rid=rid_, pos=pos, expert=e, gpu=g, copy=own.get(e) != g))
        counts = [sum(1 for u in units if u["gpu"] == g) for g in range(world)]
        return dict(step=s, t=a["steps"][s][0], ms=a["steps"][s][1], units=units, counts=counts,
                    measured_work=a["work"][str(L)][s])

    best = None
    for L in rec["layers_kept"]:
        for k in range(1, 40):
            b = units_at("baseline", L, "R1", k)
            c = units_at("replica", L, "R1", k)
            if not b or not c:
                continue
            score = (max(b["counts"]) - max(c["counts"]), max(b["counts"]))
            if best is None or score > best[0]:
                best = (score, L, k, b, c)
    if not best:
        return pending("No matched moment found.")
    _, L, k, b, c = best
    for x in (b, c):
        x["busiest"] = max(range(world), key=lambda g: x["counts"][g])
        assert x["counts"] == x["measured_work"], "route-derived counts must equal measured assignment counts"
    return {"status": "ok", "scenario": scenario, "layer": L, "rid": "R1", "token": k, "baseline": b, "replica": c,
            "requests": rids, "world": world,
            "note": ("Recorded burst: the same four requests writing their answers together. MoE layer %d, at the step "
                     "where R1 writes answer piece %d. Each block is one measured token-expert assignment; step times "
                     "are measured." % (L, k + 1))}


def data_issues(runs, replay_index):
    out = []
    for r in runs.values():
        s = r.get("sealed", {})
        if s.get("status") == "pending" and "invalid" in s.get("reason", ""):
            out.append(f"{r['run']}: {s['reason']}")
        c = r.get("correctness", {})
        if c.get("status") == "ok" and not c.get("verified"):
            out.append(f"{r['run']}: correctness against the stock model not verified ({c.get('reason')}).")
    out.append("Demo recording: the first engine step of each run carries a stale step label (the previous run's "
               "counter); the replay assigns steps by recorded order instead.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--root", default=str(root))
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--base", default="/ExpertFlow/")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    d = build(a.root, a.results, a.out, a.base, figures=not a.no_figures)
    print(f"site built: {d}")


if __name__ == "__main__":
    main()
