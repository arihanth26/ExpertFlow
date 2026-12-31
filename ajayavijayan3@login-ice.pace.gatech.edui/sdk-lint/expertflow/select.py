"""Paired statistics over independent workload sets and the automatic development freeze.

Unit of independence: one matched set (one workload sample served by every arm). Tokens, layers
and steps inside a set are never treated as independent. Rules (project choices, predeclared):
  qualify  = mean fixed-work time saving > 0 with 95% paired bootstrap lower bound > 0,
             upper 95% bound of p95 and p99 ITL degradation <= 2%, no class mean slowdown > 5%,
             no correctness or memory failure;
  select   = fastest qualifying; within 1 percentage point prefer the simpler / fewer moved bytes;
  fallback = keep the incumbent when nothing qualifies.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SIMPLICITY = ["primary", "hash", "round_robin", "local", "waterfill-local", "waterfill-stale", "waterfill-global", "greedy"]
PLACE_SIMPLICITY = ["uniform", "prefix", "eplb", "peak", "ctl-conservative", "ctl-smoothed", "ctl-speed"]


def load_blocks(run_dir, prefix=None, status="ok"):
    out = []
    for p in sorted(Path(run_dir, "blocks").glob("*.json")):
        if p.name.count(".") > 1:
            continue  # failed/partial copies
        d = json.loads(p.read_text())
        if prefix and not d["block_id"].startswith(prefix):
            continue
        if d.get("status") == status and d["block"].get("type") == "set":
            d["block"] = d.get("resolved") or d["block"]
            out.append(d)
    return out


def pair_table(blocks, ref, cand, metric="elapsed_s"):
    """Rows (set_id, scenario, ref_value, cand_value) for sets containing both arms."""
    rows = []
    for d in blocks:
        arms = d["result"].get("arms", {})
        if ref in arms and cand in arms:
            def val(s):
                if metric in ("itl_p95", "itl_p99", "ttft_p95", "ttft_p99", "e2e_p95", "e2e_p99"):
                    k, p = metric.split("_")
                    return s[k].get(p)
                if metric == "imbalance":
                    return s.get("moe", {}).get("imbalance", {}).get("mean")
                return s.get(metric)
            a, b = val(arms[ref]), val(arms[cand])
            if a is not None and b is not None and a > 0 and b > 0:
                rows.append((d["block_id"], d["block"]["scenario"], float(a), float(b)))
    return rows


def boot_mean(x, groups=None, n=10000, seed=20261229):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    if groups is None:
        sims = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    else:  # stratified by class, equal class weights
        g = np.asarray(groups)
        cls = np.unique(g)
        sims = np.zeros(n)
        for c in cls:
            xi = x[g == c]
            sims += xi[rng.integers(0, len(xi), (n, len(xi)))].mean(1) / len(cls)
    lo, hi = np.percentile(sims, [2.5, 97.5])
    m = x.mean() if groups is None else np.mean([x[np.asarray(groups) == c].mean() for c in np.unique(groups)])
    return float(m), float(lo), float(hi)


def compare(blocks, ref, cand, time_scen=("fixed",)):
    t = [r for r in pair_table(blocks, ref, cand, "elapsed_s") if r[1] in time_scen]
    gain = [100 * (1 - b / a) for _, _, a, b in t]
    out = dict(n_time_sets=len(t))
    out["time_gain"] = boot_mean(gain)
    cls = {}
    for (_, sc, a, b) in t:
        cls.setdefault(sc, []).append(100 * (1 - b / a))
    out["worst_class_gain"] = min((np.mean(v) for v in cls.values()), default=np.nan)
    for m in ("itl_p95", "itl_p99", "e2e_p95", "ttft_p95"):
        rows = pair_table(blocks, ref, cand, m)
        deg = [100 * (b / a - 1) for _, _, a, b in rows]
        out[m + "_degradation"] = boot_mean(deg)
        out[m + "_n_sets"] = len(rows)
    rows = pair_table(blocks, ref, cand, "imbalance")
    out["imbalance_change_pct"] = boot_mean([100 * (b / a - 1) for _, _, a, b in rows])
    return out


def qualifies(c, min_sets=3):
    g = c["time_gain"]
    ok = c["n_time_sets"] >= min_sets and g[0] > 0 and g[1] > 0
    for m in ("itl_p95", "itl_p99"):
        d = c[m + "_degradation"]
        ok = ok and (np.isfinite(d[2]) and d[2] <= 2.0)
    ok = ok and (not np.isfinite(c["worst_class_gain"]) or c["worst_class_gain"] >= -5)
    return bool(ok)


def pick(cands, comps, order):
    q = [a for a in cands if comps[a]["qualifies"]]
    if not q:
        return None
    best = max(comps[a]["time_gain"][0] for a in q)
    near = [a for a in q if comps[a]["time_gain"][0] >= best - 1.0]
    return min(near, key=lambda a: order.index(a) if a in order else len(order))


def select_dispatch(run_dir):
    """Stage D winner across budgets (development only). Returns dict with budget and arm spec."""
    dev = load_blocks(run_dir, "w3-D-")
    arms_by_name = {a["name"]: a for d in dev for a in d["block"]["arms"]}
    dsel = {}
    for budget in sorted({d["block"].get("budget") for d in dev if d["block"].get("budget")}):
        blocks = [d for d in dev if d["block"].get("budget") == budget]
        ref = f"D{budget}-hash"
        cands = sorted({n for d in blocks for n in d["result"]["arms"] if n != ref})
        comps = {a: compare(blocks, ref, a) for a in cands}
        for a in cands:
            comps[a]["qualifies"] = qualifies(comps[a])
        dsel[budget] = dict(reference=ref, comparisons=comps, selected=pick(cands, comps, [f"D{budget}-" + x for x in SIMPLICITY]))
    best_budget, best_gain = None, -np.inf
    for budget, v in sorted(dsel.items()):
        if v["selected"] and v["comparisons"][v["selected"]]["time_gain"][0] > best_gain + 1.0:
            best_budget, best_gain = budget, v["comparisons"][v["selected"]]["time_gain"][0]
    sel = dsel[best_budget]["selected"] if best_budget is not None else None
    budget = best_budget if best_budget is not None else (min(dsel) if dsel else 16)
    arm = arms_by_name.get(sel) or dict(policy="hash", info="global", rounds=8)
    return dict(budget=budget, selected=sel, arm={k: arm[k] for k in ("policy", "info", "rounds") if k in arm},
                incumbent_kept=sel is None, stages=dsel)


def freeze(run_dir, plan, b):
    dev = load_blocks(run_dir, "w3-")
    res = dict(rules=__doc__, stages={})
    arms_by_name = {}
    for d in dev:
        for a in d["block"]["arms"]:
            arms_by_name[a["name"]] = a
    # Stage D: dispatch under fixed placement, each budget separately
    D = [d for d in dev if d["block_id"].startswith("w3-D-")]
    dsel = {}
    for budget in sorted({d["block"].get("budget") for d in D if d["block"].get("budget") is not None}):
        blocks = [d for d in D if d["block"].get("budget") == budget]
        ref = f"D{budget}-hash"
        cands = sorted({n for d in blocks for n in d["result"]["arms"] if n != ref})
        comps = {}
        for a in cands:
            c = compare(blocks, ref, a)
            c["qualifies"] = qualifies(c)
            comps[a] = c
        order = [f"D{budget}-" + s for s in SIMPLICITY]
        dsel[budget] = dict(reference=ref, comparisons=comps, selected=pick(cands, comps, order))
    res["stages"]["D"] = dsel
    # choose budget: the one whose selected dispatcher saves most vs its reference; ties -> smaller budget
    best_budget, best_gain = None, -np.inf
    for budget, v in sorted(dsel.items()):
        if v["selected"] and v["comparisons"][v["selected"]]["time_gain"][0] > best_gain + 1.0:
            best_budget, best_gain = budget, v["comparisons"][v["selected"]]["time_gain"][0]
    if best_budget is None and dsel:
        best_budget = min(dsel)
    sel_disp = dsel.get(best_budget, {}).get("selected") if best_budget is not None else None
    disp_arm = arms_by_name.get(sel_disp) if sel_disp else None
    # Stage M: placement with the winning dispatcher (already fixed in plan via 'Mdisp' marker)
    Mb = [d for d in dev if d["block_id"].startswith("w3-M-")]
    msel = {}
    if Mb:
        ref = "M-prefix"
        cands = sorted({n for d in Mb for n in d["result"]["arms"] if n != ref and not n.endswith("shadow")})
        comps = {}
        for a in cands:
            c = compare(Mb, ref, a, time_scen=("fixed", "shift", "reversal", "burst", "stable"))
            c["qualifies"] = qualifies(c)
            comps[a] = c
        msel = dict(reference=ref, comparisons=comps, selected=pick(cands, comps, ["M-" + s for s in PLACE_SIMPLICITY]))
        # realized payback vs matched shadow (decides, never moves)
        pay = []
        for d in Mb:
            arms = d["result"]["arms"]
            for n, s in arms.items():
                if n.startswith("M-ctl-") and not n.endswith("shadow") and n + "-shadow" in arms:
                    pay.append(dict(set=d["block_id"], arm=n, active_s=s["elapsed_s"], shadow_s=arms[n + "-shadow"]["elapsed_s"],
                                    moves=s.get("controller", {}).get("moves"), saved_s=arms[n + "-shadow"]["elapsed_s"] - s["elapsed_s"]))
        msel["payback_vs_shadow"] = pay
    res["stages"]["M"] = msel
    # Baselines: strongest feasible baseline on development fixed-work time
    J = [d for d in dev if d["block_id"].startswith("w3-J-")]
    base_names = ["M-uniform", "M-prefix", "M-eplb", "M-peak"]
    base_time = {}
    for n in base_names:
        v = [d["result"]["arms"][n]["elapsed_s"] for d in Mb if n in d["result"]["arms"] and d["block"]["scenario"] == "fixed"]
        if v:
            base_time[n] = float(np.mean(v))
    strongest = min(base_time, key=base_time.get) if base_time else "M-prefix"
    res["baselines_dev_fixed_mean_s"] = base_time
    res["strongest_baseline"] = strongest
    # Final arms
    def arm(name, a):
        a = dict(a)
        a["name"] = name
        return a
    baseline = arm("baseline", arms_by_name.get(strongest, dict(placement="prefix", policy="hash")))
    cand = dict(baseline)
    labels = []
    if disp_arm and disp_arm["policy"] != baseline.get("policy"):
        cand.update({k: disp_arm[k] for k in ("policy", "info", "rounds") if k in disp_arm})
        labels.append(f"dispatch={sel_disp}")
    if msel.get("selected"):
        ma = arms_by_name[msel["selected"]]
        cand.update({k: ma[k] for k in ("placement", "controller") if k in ma})
        labels.append(f"placement={msel['selected']}")
    cand["name"] = "candidate"
    viable = bool(labels)
    if not viable:
        # diagnostic: strongest development challenger, clearly labeled; selected policy stays static
        # only arms whose configuration differs from the baseline: an identical challenger makes the sealed
        # comparison an A/A test (this happened once: D32-primary vs uniform-primary; see docs/FAILURES.md)
        best = None
        for budget, v in dsel.items():
            for a, c in v["comparisons"].items():
                da = arms_by_name[a]
                if all(da.get(k) == baseline.get(k) for k in ("policy", "info", "rounds")):
                    continue
                if best is None or c["time_gain"][0] > best[1]:
                    best = (a, c["time_gain"][0])
        if best:
            da = arms_by_name[best[0]]
            cand.update({k: da[k] for k in ("policy", "info", "rounds") if k in da})
            labels.append(f"diagnostic challenger={best[0]} (no qualifying change; selected policy is static)")
    cand["extra"] = baseline["extra"] = best_budget if best_budget is not None else baseline.get("extra", 16)
    res["arms"] = dict(baseline=baseline, candidate=cand)
    res["selected_label"] = labels
    res["viable_change"] = viable
    res["budget"] = cand["extra"]
    res["primary_comparison"] = "candidate vs baseline: fixed-work elapsed time (primary); ITL p95/p99 at matched load (tails)"
    res["hash"] = hashlib.sha256(json.dumps(res["arms"], sort_keys=True).encode()).hexdigest()
    return json.loads(json.dumps(res, default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o)))
