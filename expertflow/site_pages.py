"""Build-time HTML fragments for the static site. Every number is read from the site data built by ``site_data``.

Pages contain markers that ``render`` expands:
  <!--#gen NAME-->      generated fragment (see GENERATORS)
  {{v:KEY}}              a value from ``values(site)``; a missing value renders as "pending"
  {{i:Term|Text}}        an accessible info button with a short explanation
"""
from __future__ import annotations

import html
import itertools
import json
import re
from pathlib import Path

_tip_ids = itertools.count(1)


def esc(x):
    return html.escape(str(x), quote=True)


def info(term, text):
    n = next(_tip_ids)
    return (f'<span class="info"><button type="button" class="info-btn" aria-label="What does {esc(term)} mean?" '
            f'aria-expanded="false" aria-describedby="tip-{n}">i</button>'
            f'<span class="info-tip" role="tooltip" id="tip-{n}" hidden>{text}'
            f'<button type="button" class="info-close" aria-label="Close explanation">&times;</button></span></span>')


def fmt(x, nd=1, sign=False, comma=True):
    if x is None:
        return "pending"
    return f"{x:+,.{nd}f}" if sign else (f"{x:,.{nd}f}" if comma else f"{x:.{nd}f}")


def _tab(tid, pid, fid, label, selected):
    extra = "" if selected else ' tabindex="-1"'
    return (f'<button role="tab" class="tab" id="{tid}-{fid}" aria-controls="{pid}-{fid}" '
            f'aria-selected="{"true" if selected else "false"}"{extra}>{label}</button>')


def runs_by_model(site):
    return {r["model_key"]: r for r in site["runs"].values()}


# ----------------------------------------------------------------------------------------------
# values used in prose

def values(site):
    v = {}
    R = runs_by_model(site)
    q = R.get("qwen")
    m = R.get("mixtral")
    if q and q["development"].get("status") == "ok":
        d = {(r["budget"], r["policy"]): r for r in q["development"]["dispatch"]}
        wf = d.get((16, "waterfill-global"))
        if wf:
            v["wf_ratio"] = f"{1 - wf['time_gain_pct'] / 100:.2f}"
            v["wf_gain"] = fmt(wf["time_gain_pct"], 1, sign=True)
            v["wf_ci"] = f"{wf['time_gain_lo']:+.1f} to {wf['time_gain_hi']:+.1f}"
            v["wf_imb"] = fmt(-wf["imbalance_change_pct"], 1)
            v["wf_imb_ci"] = f"{-wf['imbalance_change_pct_hi']:.1f} to {-wf['imbalance_change_pct_lo']:.1f}"
            v["wf_n"] = str(wf["n_sets"])
        wfs = [r for (b, p), r in d.items() if p.startswith("waterfill")]
        if wfs:
            v["wf_imb_range"] = f"{min(-r['imbalance_change_pct'] for r in wfs):.0f} to {max(-r['imbalance_change_pct'] for r in wfs):.0f}"
            v["wf_slow_range"] = f"{min(1 - r['time_gain_pct'] / 100 for r in wfs):.2f} to {max(1 - r['time_gain_pct'] / 100 for r in wfs):.2f}"
        rr = [r for (b, p), r in d.items() if p in ("round_robin", "local")]
        if rr:
            v["rr_range"] = f"{min(-r['time_gain_pct'] for r in rr):.0f} to {max(-r['time_gain_pct'] for r in rr):.0f}"
        pr = [r for (b, p), r in d.items() if p == "primary"]
        if pr:
            v["primary_range"] = f"{min(r['time_gain_pct'] for r in pr):.1f} to {max(r['time_gain_pct'] for r in pr):.1f}"
        pl = q["development"]["placement"]
        if pl:
            v["pl_worst"] = fmt(min(r["time_gain_pct"] for r in pl), 1, sign=True)
            v["pl_best"] = fmt(max(r["time_gain_pct"] for r in pl), 1, sign=True)
            v["pl_n"] = str(pl[0]["n_sets"])
        v["selected_label"] = esc("; ".join(q["development"].get("selected_label") or []))
        v["freeze_hash"] = (q["development"].get("hash") or "")[:12]
    for key, run in (("q", q), ("m", m)):
        if not run:
            continue
        c = run["calibration"]
        if c.get("status") == "ok":
            v[f"{key}_move_ms"] = fmt(c["move_ms"], 0)
            v[f"{key}_save_ms"] = f"{c['per_step_saving_ms']:.4f}"
            v[f"{key}_H"] = f"{c['H']:,}"
            v[f"{key}_copy_fixed_ms"] = fmt(c["cost"]["copy_fixed_ms"], 0)
            v[f"{key}_expert_mb"] = fmt(c["cost"]["expert_bytes"] / 2 ** 20, 0)
            v[f"{key}_copy_gbps"] = fmt(c["cost"]["copy_GBps"], 0)
            v[f"{key}_c0"] = f"{c['cost']['c0']:.3f}"
            v[f"{key}_c1"] = f"{c['cost']['c1']:.6f}"
            v[f"{key}_n0"] = f"{c['cost']['n0']:.3f}"
            v[f"{key}_n1"] = f"{c['cost']['n1']:.6f}"
            v[f"{key}_rho"] = f"{c['cost']['rho']:.2f}"
            v[f"{key}_fit_mae"] = f"{c['fit']['mae_ms']:.2f}" if c["fit"].get("mae_ms") is not None else "n/a"
            v[f"{key}_fit_n"] = f"{c['fit']['n']:,}" if c["fit"].get("n") else "n/a"
            mig = c.get("migration") or []
            if mig:
                v[f"{key}_mig_ms_range"] = f"{min(x['ms'] for x in mig):,.0f} to {max(x['ms'] for x in mig):,.0f}"
            ph = {p["run"]: p for p in c["phases"]}
            a, b = ph.get("fixed/primary"), ph.get("fixed/round_robin")
            if a and b:
                v[f"{key}_decide_p"] = f"{a['decide']:.2f}"
                v[f"{key}_decide_rr"] = f"{b['decide']:.2f}"
                v[f"{key}_compute_p"] = f"{a['compute']:.2f}"
                v[f"{key}_layer_p"] = f"{a['layer_ms_mean']:.2f}"
        pb = run.get("payback")
        if pb:
            v[f"{key}_net_pers"] = fmt(pb["net_at_persistence_ms"], 0)
            v[f"{key}_pers"] = str(pb["persistence_steps"])
        cr = run["correctness"]
        if cr.get("status") == "ok":
            ck = {c["name"]: c for c in cr["checks"]}
            st = ck.get("ep_primary_vs_stock_hf")
            if st:
                v[f"{key}_stock_flips"] = str(st["flips"])
                v[f"{key}_stock_bound"] = f"{st['flip_bound']:g}"
                v[f"{key}_stock_top1"] = f"{st['top1_agree'] * 100:.1f}"
                v[f"{key}_stock_n"] = str(st["n"])
            reps = [c for c in cr["checks"] if c["name"] != "ep_primary_vs_stock_hf"]
            if reps:
                v[f"{key}_rep_flips"] = f"{min(c['flips'] for c in reps)} to {max(c['flips'] for c in reps)}"
                v[f"{key}_floor"] = str(cr["floor"].get("flips"))
                v[f"{key}_bound"] = f"{reps[0]['flip_bound']:g}"
    if m and m.get("cross_check"):
        xs = [r for r in m["cross_check"] if r["arm"] == "X-dispatch" and r["scenario"] == "fixed"]
        if xs:
            v["mx_wf_fixed"] = fmt(sum(r["change_pct"] for r in xs) / len(xs), 0, sign=True)
            v["mx_wf_n"] = str(len(xs))
    rp = site.get("replay") or {}
    for s in rp.get("scenarios", []):
        v[f"rp_{s['id']}_base"] = f"{s['makespan_baseline_s']:.2f}"
        v[f"rp_{s['id']}_rep"] = f"{s['makespan_replica_s']:.2f}"
        v[f"rp_{s['id']}_ratio"] = f"{s['matched']['makespan_ratio']:.2f}"
    if rp.get("scenarios"):
        ratios = [s["matched"]["makespan_ratio"] for s in rp["scenarios"]]
        v["rp_ratio_range"] = f"{min(ratios):.1f} to {max(ratios):.1f}"
    if q:
        sp = q["sealed"].get("progress") or {}
        v["sealed_sets"] = str(sp.get("sets_summarized", 0))
        v["sealed_planned"] = str(sp.get("blocks_planned") or "?")
        v["sealed_status"] = esc(q["sealed"].get("reason", ""))
        v["q_rev"] = q["model"]["revision"]
    if m:
        v["m_rev"] = m["model"]["revision"]
    pr = site.get("policy_replay") or {}
    if pr.get("status") == "ok" and pr.get("scenarios"):
        s0 = pr["scenarios"][0]
        v["model_experts"] = str(s0["experts"])
        v["model_topk"] = str(s0["top_k"])
        v["model_layers"] = str(s0["n_layers"])
        v["model_world"] = str(s0["world"])
    if q:
        sv = q.get("sealed_v1") or {}
        if sv.get("status") == "ok":
            v["v1_ratio"] = f"{sv['ratio_mean']:.2f}"
            v["v1_n"] = str(sv["n_pairs"])
            v["v1_slower"] = str(sv["candidate_slower"])
            v["v1_quality_n"] = str(len(sv["quality"]))
            v["v1_quality_ok"] = str(sum(1 for x in sv["quality"] if x.get("verdict") == "noninferior"))
        dg = (q.get("correctness") or {}).get("diagnostic") or {}
        if dg.get("status") == "ok":
            v["m2_outcome"] = esc(dg["outcome"] or "")
            v["m2_code"] = esc((dg["outcome"] or "").split(" ")[0])
            v["m2_fp32_flips"] = str(dg["fp32_flips"])
            v["m2_positions"] = str(dg["positions"])
            v["m2_stock_backend_flips"] = str(dg["stock_backend_flips"])
        c = q.get("calibration") or {}
        if c.get("bytes_per_remote_assignment"):
            v["q_bytes_per_assignment"] = f"{c['bytes_per_remote_assignment'] / 1024:,.0f}"
        if c.get("remote_fraction_primary") is not None:
            v["q_remote_pct"] = f"{c['remote_fraction_primary'] * 100:.0f}"
    v["build_date"] = site.get("generated", "")
    return v


# ----------------------------------------------------------------------------------------------
# results fragments

def _tile(t):
    pend = t.get("status") in ("pending",) or (t.get("base") is None and t.get("status") != "unavailable")
    cls = "tile is-pending" if pend else "tile"
    lab = esc(t["label"])
    tips = {
        "out_tok_s": "Answer tokens produced per second across all GPUs, for the same fixed amount of work.",
        "e2e_p99": "99 out of 100 requests finish within this time, approximately.",
        "imbalance_mean": "Work on the busiest GPU divided by the average GPU's work in each layer. 1.0 means perfectly even.",
        "dispatch_bytes": "Token data copied to other GPUs before expert work. On these slices it travels through host memory.",
        "quality": "Accuracy difference on a benchmark, in percentage points. Negative means the candidate got fewer right.",
        "cost": "Estimated dollars per million answer tokens. Needs a documented hourly price for the hardware.",
    }
    head = f'<div class="label">{lab}{info(t["label"], tips.get(t["key"], ""))}</div>'
    if t.get("status") == "pending":
        return (f'<div class="{cls}">{head}<div><span class="badge badge-pending">Pending</span></div>'
                f'<div class="reason">{esc(t.get("reason", ""))}</div></div>')
    body = []
    if t.get("status") in ("not reported", "unavailable"):
        body.append(f'<div><span class="badge badge-pending">{"Not reported" if t["status"] == "not reported" else "Unavailable"}</span></div>')
        body.append(f'<div class="reason">{esc(t.get("reason", ""))}</div>')
        if t.get("base") is not None:
            body.append(f'<div class="cmp"><b>{esc(t.get("sub_label", ""))}</b></div>')
    unit = esc(t.get("unit", "")) if t.get("status") not in ("not reported", "unavailable") else ("ms" if t["key"] == "e2e_p99" else "GPU-h / M tokens")
    if t.get("key") == "quality" and t.get("diff") is not None:
        ci = t.get("ci") or [None, None]
        body.append(f'<div class="vals"><span class="v">{t["diff"]:+.2f}</span><span class="unit">percentage points</span></div>')
        body.append(f'<div class="cmp">{esc(t["baseline"])} {t["base"]:.2f}% vs {esc(t["candidate"])} {t["cand"]:.2f}%. '
                    f'95% interval {ci[0]:+.2f} to {ci[1]:+.2f}; n={t["n"]} questions.</div>')
    elif t.get("base") is not None:
        b, c = t["base"], t["cand"]
        ch = (c - b) / b * 100 if b else None
        if t.get("change_pct") is not None:
            # use the paired per-set change from the freeze, so the point matches its interval
            ch = t["change_pct"]
        worse = ch is not None and ((ch < 0) if t.get("better") == "higher" else (ch > 0))
        nd = 2 if abs(b) < 10 else 1
        if t["key"] == "imbalance_mean":
            nd = 3
        body.append(f'<div class="vals"><span class="v">{c:,.{nd}f}</span><span class="unit">{unit} with {esc(t["candidate"]).lower()}</span></div>')
        body.append(f'<div class="cmp">vs {b:,.{nd}f} {unit} with {esc(t["baseline"]).lower()}</div>')
        if ch is not None:
            word = "worse" if worse else "better"
            extra = ""
            if t.get("ci") and t["ci"][0] is not None:
                extra = f" (paired mean over sets, 95% interval {t['ci'][0]:+.1f}% to {t['ci'][1]:+.1f}%)"
            body.append(f'<div class="delta {word}">{ch:+.1f}% ({word}){extra}</div>')
    body.append(f'<div class="tiny muted">{esc(t.get("note", ""))} Scope: {esc(t.get("scope", ""))}, '
                f'{esc(t.get("model", ""))}, {esc(t.get("workload", ""))}.</div>')
    return f'<div class="{cls}">{head}{"".join(body)}</div>'


def gen_headline(site):
    q = runs_by_model(site).get("qwen")
    if not q:
        return '<div class="pending-panel">No Qwen run summarized yet.</div>'
    sealed = q.get("headline_sealed")
    dev = q.get("headline_dev") or []
    out = ['<div class="scope-tabs" role="tablist" aria-label="Result scope">',
           '<button role="tab" class="tab" id="tab-dev" aria-controls="panel-dev" aria-selected="true">Development (measured)</button>',
           '<button role="tab" class="tab" id="tab-sealed" aria-controls="panel-sealed" aria-selected="false" tabindex="-1">Sealed evaluation</button>',
           '</div>',
           '<div role="tabpanel" id="panel-dev" aria-labelledby="tab-dev">',
           '<p class="small muted">Development data, used to choose the policy. Not the sealed final evaluation. '
           'Each tile names its own comparison.</p><div class="tiles">']
    out += [_tile(t) for t in dev]
    out.append('</div></div><div role="tabpanel" id="panel-sealed" aria-labelledby="tab-sealed" hidden>')
    if q["sealed"].get("decision") == "reject_invalid":
        out.append('<p class="small"><b>Completed, rejected by the correctness gate.</b> '
                   'The original evaluation did not establish a validated speedup; timings are descriptive only. '
                   'The later float32 diagnostic investigates the original reference discrepancy but does not change the verdict.</p>')
    elif sealed:
        sp = q["sealed"].get("progress") or {}
        out.append(f'<p class="small muted">Sealed comparison: static policy (uniform placement, primary dispatch) against a '
                   f'labeled diagnostic challenger (round-robin copy dispatch), on held-out test workloads. '
                   f'{sp.get("sets_summarized", 0)} matched sealed sets have been summarized so far '
                   f'(plan: {sp.get("blocks_planned") or "unknown"} sealed blocks including quality and load runs). '
                   'No sealed number is shown until the evaluation completes and the gate runs cleanly.</p><div class="tiles">')
        out += [_tile(t) for t in sealed]
        out.append('</div>')
    else:
        out.append('<p>Sealed results are available; see the tables below.</p>')
    out.append('</div>')
    return "\n".join(out)


def _table(rows, cols, caption=None, cls=""):
    h = ['<div class="table-wrap"><table class="%s">' % cls]
    if caption:
        h.append(f"<caption>{caption}</caption>")
    h.append("<thead><tr>" + "".join(f'<th scope="col" class="{"num" if n else ""}">{esc(lab)}</th>' for lab, _, n in cols) + "</tr></thead><tbody>")
    for r in rows:
        tds = []
        for lab, f, n in cols:
            val = f(r)
            tds.append(f'<td class="{"num" if n else ""}">{val if isinstance(val, str) else esc(val)}</td>')
        h.append("<tr>" + "".join(tds) + "</tr>")
    h.append("</tbody></table></div>")
    return "".join(h)


def _n(x, nd=1, sign=False):
    if x is None:
        return '<span class="muted">n/a</span>'
    return f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}"


def _ci(r, k, nd=1):
    lo, hi = r.get(k + "_lo"), r.get(k + "_hi")
    if lo is None:
        return '<span class="muted">n/a</span>'
    return f"{lo:+.{nd}f} to {hi:+.{nd}f}"


def figure_block(fig, data_table_html=""):
    base = "assets/figures/"
    fid = fig["id"]
    return (f'<figure class="chart" id="fig-{fid}"><img src="{base}{fig["svg"]}" alt="{esc(fig["alt"])}" loading="lazy" '
            f'width="1200" height="450"><figcaption><b>{esc(fig["title"])}.</b> {esc(fig["units"])}. '
            f'Source: <code>{esc(fig["source"])}</code>.</figcaption>'
            f'<div class="fig-links"><a href="{base}{fig["svg"]}" download>SVG</a><a href="{base}{fig["png"]}" download>PNG (high resolution)</a>'
            f'<a href="data/figures/{fid}.json" download>Plotted values (JSON)</a></div>'
            f'{data_table_html}</figure>')


def _fig(site, fid):
    return next((f for f in site.get("figures", []) if f["id"] == fid), None)


def _fig_or_pending(site, fid, table=""):
    f = _fig(site, fid)
    if not f:
        return '<div class="pending-panel">Chart pending: its source data is not available yet.</div>'
    return f'<p class="takeaway">{esc(f["takeaway"])}</p>' + figure_block(f, table)


def _details(summary, body):
    return f'<details><summary>{summary}</summary><div class="details-body">{body}</div></details>'


def gen_q1(site):
    q = runs_by_model(site).get("qwen")
    rows = [r for r in q["arms"].get("D_load", []) if r["extra"] == "16"]
    tbl = _table(rows, [("Arm", lambda r: r["arm"], False), ("Workload", lambda r: r["scenario"], False),
                        ("Offered load (req/s)", lambda r: _n(r["rate_req_s"], 2), True),
                        ("Sets", lambda r: str(r["n_sets"]), True),
                        ("Met targets (%)", lambda r: _n(r["slo_attainment"] * 100 if r["slo_attainment"] is not None else None, 1), True),
                        ("Goodput (req/s)", lambda r: _n(r["goodput_req_s"], 2), True),
                        ("Completed (req/s)", lambda r: _n(r["req_s"], 2), True)],
                 caption="Mean over matched sets. Goodput counts requests that met every service target, per measured second.")
    pend = ('<div class="pending-panel"><b>Load curve pending.</b> Throughput and goodput across offered loads come from the '
            'sealed load runs (25, 50, 100 and 125 percent of measured capacity), which are part of the sealed evaluation. '
            'Development measured one load only, shown here.</div>')
    return _fig_or_pending(site, "on-time", _details("Data table", tbl)) + pend


def gen_q2(site):
    q = runs_by_model(site).get("qwen")
    rows = [r for r in q["development"]["dispatch"]]
    tbl = _table(rows, [("Policy", lambda r: esc(r["label"]), False), ("Copy slots", lambda r: str(r["budget"]), True),
                        ("ITL p95 change %", lambda r: _n(r["itl_p95_degradation"], 1, True), True),
                        ("95% interval", lambda r: _ci(r, "itl_p95_degradation"), True),
                        ("ITL p99 change %", lambda r: _n(r["itl_p99_degradation"], 1, True), True),
                        ("95% interval", lambda r: _ci(r, "itl_p99_degradation"), True),
                        ("Request p95 change %", lambda r: _n(r["e2e_p95_degradation"], 1, True), True),
                        ("First token p95 change %", lambda r: _n(r["ttft_p95_degradation"], 1, True), True),
                        ("Sets", lambda r: str(r["tail_n_sets"]), True)],
                 caption="Paired change against hash dispatch at the same budget. Positive means slower. ITL = time between tokens.")
    note = ('<p class="small muted">Per-request p99 is not shown: each set has 256 requests, below the predeclared floor of '
            '10,000 events for a p99. Time-between-token percentiles use about 33,000 gaps per set.</p>')
    return _fig_or_pending(site, "tail-latency", _details("Data table, both budgets", tbl)) + note


def gen_q3(site):
    q = runs_by_model(site).get("qwen")
    parts = ['<div class="subtabs" role="tablist" aria-label="Where did time go views">']
    tabs = [("imbalance-vs-time", "Imbalance vs speed"), ("layer-phases", "Inside one layer"),
            ("payback", "Moving copies: payback"), ("controller-shadow", "Controller vs no-move")]
    for i, (fid, lab) in enumerate(tabs):
        parts.append(_tab("t3", "p3", fid, lab, i == 0))
    parts.append("</div>")
    tables = {
        "layer-phases": _table(_fig(site, "layer-phases")["data"] if _fig(site, "layer-phases") else [],
                               [("Model", lambda r: r["model"], False), ("Phase", lambda r: esc(site["phase_labels"].get(r["phase"], r["phase"])), False),
                                ("Primary (ms)", lambda r: _n(r["primary_ms"], 3), True), ("Round robin (ms)", lambda r: _n(r["round_robin_ms"], 3), True)],
                               caption="Mean per MoE layer step in the calibration run (fixed workload)."),
        "imbalance-vs-time": _table(_fig(site, "imbalance-vs-time")["data"] if _fig(site, "imbalance-vs-time") else [],
                                    [("Policy", lambda r: esc(site["policy_labels"].get(r["policy"], r["policy"])), False),
                                     ("Imbalance change %", lambda r: _n(r["imbalance_change_pct"], 1, True), True),
                                     ("Time saved %", lambda r: _n(r["time_gain_pct"], 1, True), True)],
                                    caption="16 extra slots, against hash dispatch."),
        "controller-shadow": _table(q["development"]["payback_vs_shadow"],
                                    [("Set", lambda r: r["set"], False), ("Workload", lambda r: r["scenario"], False),
                                     ("Active (s)", lambda r: _n(r["active_s"], 2), True), ("Shadow (s)", lambda r: _n(r["shadow_s"], 2), True),
                                     ("Saved (s)", lambda r: _n(r["saved_s"], 2, True), True)],
                                    caption="Conservative controller against its matched no-move shadow replay."),
        "payback": _table(_fig(site, "payback")["data"] if _fig(site, "payback") else [],
                          [("Model", lambda r: r["model"], False), ("Measured move stall (ms)", lambda r: _n(r["move_ms"], 0), True),
                           ("Predicted saving per step (ms)", lambda r: f"{r['per_step_saving_ms']:.5f}", True),
                           ("Break-even (steps)", lambda r: f"{r['break_even_steps']:,}", True),
                           ("Busy set persists (steps)", lambda r: str(r["persistence_steps"]), True),
                           ("Net at persistence (ms)", lambda r: _n(r["net_at_persistence_ms"], 0, True), True)],
                          caption="Derived from calibration measurements."),
    }
    for i, (fid, _) in enumerate(tabs):
        parts.append(f'<div role="tabpanel" id="p3-{fid}" aria-labelledby="t3-{fid}"{"" if i == 0 else " hidden"}>')
        parts.append(_fig_or_pending(site, fid, _details("Data table", tables.get(fid, ""))))
        parts.append("</div>")
    parts.append('<p class="small muted">Bytes sent between GPUs per set are in the headline tiles and the full measures table. '
                 'Paired rank-load heatmaps are not shown: the summary tables keep per-run load statistics, not per-layer '
                 'rank loads, so a heatmap would need raw records that stay private. Energy per token is not available on '
                 'MIG slices (power cannot be attributed to one slice).</p>')
    return "\n".join(parts)


def gen_q4(site):
    q = runs_by_model(site).get("qwen")
    parts = ['<div class="subtabs" role="tablist" aria-label="What helped views">']
    tabs = [("dispatch-time", "Dispatch (per token)"), ("placement-time", "Placement (occasional)"),
            ("mixtral-cross-check", "Mixtral cross-check")]
    for i, (fid, lab) in enumerate(tabs):
        parts.append(_tab("t4", "p4", fid, lab, i == 0))
    parts.append("</div>")
    dtab = _table(q["development"]["dispatch"],
                  [("Policy", lambda r: esc(r["label"]), False), ("Copy slots", lambda r: str(r["budget"]), True),
                   ("Time saved vs hash %", lambda r: _n(r["time_gain_pct"], 1, True), True),
                   ("95% interval", lambda r: _ci(r, "time_gain"), True),
                   ("Worst workload %", lambda r: _n(r["worst_class_gain_pct"], 1, True), True),
                   ("Imbalance change %", lambda r: _n(r["imbalance_change_pct"], 1, True), True),
                   ("Sets", lambda r: str(r["n_sets"]), True),
                   ("Qualified", lambda r: "yes" if r["qualifies"] else "no", False)],
                  caption="Development, fixed-work time against hash dispatch. Qualified = met every predeclared rule.")
    ptab = _table(q["development"]["placement"],
                  [("Placement", lambda r: esc(r["label"]), False), ("Time saved vs prefix-fit %", lambda r: _n(r["time_gain_pct"], 2, True), True),
                   ("95% interval", lambda r: _ci(r, "time_gain", 2), True), ("ITL p95 change %", lambda r: _n(r["itl_p95_degradation"], 1, True), True),
                   ("Sets", lambda r: str(r["n_sets"]), True), ("Qualified", lambda r: "yes" if r["qualifies"] else "no", False)],
                  caption="Development, against prefix-fit replication with hash dispatch.")
    m = runs_by_model(site).get("mixtral")
    mtab = _table((m or {}).get("cross_check", []),
                  [("Set", lambda r: r["set"], False), ("Workload", lambda r: r["scenario"], False), ("Arm", lambda r: r["arm"], False),
                   ("Hash (s)", lambda r: _n(r["baseline"], 2), True), ("Arm (s)", lambda r: _n(r["candidate"], 2), True),
                   ("Change %", lambda r: _n(r["change_pct"], 1, True), True)],
                  caption="Mixtral-8x7B on 4 slices, elapsed time per matched set against hash dispatch.")
    tables = {"dispatch-time": dtab, "placement-time": ptab, "mixtral-cross-check": mtab}
    for i, (fid, _) in enumerate(tabs):
        parts.append(f'<div role="tabpanel" id="p4-{fid}" aria-labelledby="t4-{fid}"{"" if i == 0 else " hidden"}>')
        parts.append(_fig_or_pending(site, fid, _details("Data table", tables[fid])))
        parts.append("</div>")
    j = q["arms"].get("J") or []
    if j:
        jt = _table(j, [("Arm", lambda r: r["arm"], False), ("Workload", lambda r: r["scenario"], False),
                        ("Dispatch", lambda r: r["policy"], False), ("Sets", lambda r: str(r["n_sets"]), True),
                        ("Elapsed (s)", lambda r: _n(r["elapsed_s"], 2), True), ("Output tok/s", lambda r: _n(r["out_tok_s"], 1), True),
                        ("ITL p95 (ms)", lambda r: _n(r["itl_p95"], 1), True)],
                    caption="Static vs adaptive placement crossed with hash vs selected dispatch (development, means over sets).")
        parts.append(_details("Static, dispatch only, placement only and both (joint stage)", jt))
    parts.append('<p class="small muted">External baseline: hash dispatch reproduces the vLLM-style choice of copy and is '
                 'the strongest compatible baseline run here. Other serving systems were not run on this hardware.</p>')
    return "\n".join(parts)


def gen_q5(site):
    R = runs_by_model(site)
    q = R.get("qwen")
    parts = []
    parts.append(_fig_or_pending(site, "equivalence-flips"))
    gen_rows = []
    for key, run in R.items():
        for g in run["correctness"].get("generation", []):
            gen_rows.append(dict(model=key, **g))
    parts.append(_details("Generated text agreement (greedy decoding, against the distributed primary path)",
                          _table(gen_rows, [("Model", lambda r: r["model"], False), ("Policy", lambda r: r["policy"], False),
                                            ("Exact sequences", lambda r: f"{r['exact']} of {r['n']}", True),
                                            ("Token agreement %", lambda r: _n(r["token_agreement"] * 100, 1), True)],
                                 caption="Small prompt set; later tokens differ once one early token differs.")))
    eq_rows = []
    for key, run in R.items():
        for c in run["correctness"].get("checks", []):
            eq_rows.append(dict(model=key, **c))
    parts.append(_details("Numerical agreement details",
                          _table(eq_rows, [("Model", lambda r: r["model"], False), ("Comparison", lambda r: r["name"], False),
                                           ("Positions", lambda r: str(r["n"]), True), ("Top-1 agree %", lambda r: _n(r["top1_agree"] * 100, 2), True),
                                           ("Non-tie flips", lambda r: str(r["flips"]), True), ("Bound", lambda r: _n(r["flip_bound"], 2), True),
                                           ("Mean KL", lambda r: f"{r['kl_mean']:.5f}", True), ("KL bound", lambda r: f"{r['kl_bound']:.5f}", True),
                                           ("Within bound", lambda r: "yes" if r["ok"] else '<b>no</b>', False)],
                                 caption="Teacher-forced next-token comparison. Bounds come from the measured batching noise floor.")))
    dg = (q or {}).get("correctness", {}).get("diagnostic") or {}
    if dg.get("status") == "ok":
        parts.append(
            '<div class="panel"><h3>Later diagnostic: why the original equivalence check failed</h3>'
            f'<p class="small">Outcome: <b>{esc(dg["outcome"] or "")}</b>. Teacher-forced comparison over '
            f'{dg["positions"]} positions against a float32 stock Hugging Face reference (harness checks '
            f'{"passed" if dg["harness_ok"] else "did not pass"}).</p><ul class="small">'
            f'<li>Distributed path in float32: {dg["fp32_flips"]} top-1 flips, mean KL {dg["fp32_kl"]:.1e}.</li>'
            f'<li>In bfloat16: {dg["bf16_ep_flips"]} flips for the distributed path and {dg["bf16_stock_flips"]} for the '
            f'stock model (mean KL {dg["bf16_ep_kl"]:.4f} and {dg["bf16_stock_kl"]:.4f}).</li>'
            f'<li>The stock bfloat16 model alone differs by {dg["stock_backend_flips"]} flips when only its attention '
            'backend changes, so a bfloat16 stock reference cannot certify equivalence at the original bound.</li></ul>'
            '<p class="small muted">The decision rules were written before the diagnostic ran (docs/correctness.md). '
            'This is separate evidence and does not change the frozen V1 result, which stays rejected.</p></div>')
    parts.append(_fig_or_pending(site, "quality-dev"))
    qd = q["quality_dev"].get("paired", {})
    if "wikitext2_ppl_rel" in qd:
        w = qd["wikitext2_ppl_rel"]
        parts.append(f'<p class="small">WikiText-2 perplexity (reported separately, never combined with accuracy): '
                     f'{w["base"]:.4f} with hash vs {w["cand"]:.4f} with the selected policy, a relative change of '
                     f'{w["rel"] * 100:+.3f}% over {w["tokens"]:,} tokens (margin +1%).</p>')
    if q["sealed"]["progress"].get("quality_complete"):
        parts.append('<p class="small"><b>Sealed quality runs are complete.</b> This is separate from the '
                     'sealed performance verdict. HumanEval was not run.</p>')
    else:
        parts.append('<div class="pending-panel"><b>Sealed quality: pending.</b> The full-test quality '
                     'runs are not complete' + (f' (missing: {esc(", ".join(q["sealed"]["progress"].get("quality_missing") or []))})' if q["sealed"]["progress"].get("quality_missing") else "") +
                     '. HumanEval was not run.</div>')
    return "\n".join(parts)


def gen_q6(site):
    q = runs_by_model(site).get("qwen")
    m = runs_by_model(site).get("mixtral")
    rows = []
    for key, run in (("qwen", q), ("mixtral", m)):
        if not run:
            continue
        tbl = run["arms"].get("D_fixed") if key == "qwen" else run["arms"].get("X")
        for r in tbl or []:
            if key == "qwen" and r["extra"] != "16":
                continue
            if key == "mixtral" and r["scenario"] != "fixed":
                continue
            rows.append(dict(model=key, **r))
    tbl = _table(rows, [("Model", lambda r: r["model"], False), ("Arm", lambda r: r["arm"], False), ("Sets", lambda r: str(r["n_sets"]), True),
                        ("GPU-hours per M output tokens", lambda r: _n(r["gpu_h_per_m_out"], 2), True),
                        ("Peak memory per slice (GB)", lambda r: _n(r["peak_mem_gb"], 2), True),
                        ("Energy per token", lambda r: '<span class="muted">unavailable</span>', False),
                        ("Dollars per M tokens", lambda r: '<span class="muted">unavailable</span>', False)],
                 caption="Fixed-work sets, mean over sets. Slice-hours count each allocated MIG slice as one GPU.")
    return ('<p class="takeaway">Slower dispatch costs more GPU time for the same answers. Dollar and energy figures are not '
            'shown because no documented hourly rate is recorded for this hardware and power on MIG slices cannot be '
            'attributed to one job.</p>' + tbl +
            '<p class="small muted">Scaling efficiency is not reported: each model ran on one slice count only (Qwen on 8, '
            'Mixtral on 4), so there is no compatible smaller reference.</p>')


def gen_all_measures(site):
    rows = []
    for run in site["runs"].values():
        for grp, tbl in run["arms"].items():
            for r in tbl:
                rows.append(dict(model=run["model_key"], stage=grp, **r))
    cols = [("Model", lambda r: r["model"], False), ("Stage", lambda r: r["stage"], False), ("Arm", lambda r: r["arm"], False),
            ("Workload", lambda r: r["scenario"], False), ("Sets", lambda r: str(r["n_sets"]), True),
            ("Elapsed (s)", lambda r: _n(r["elapsed_s"], 2), True), ("Output tok/s", lambda r: _n(r["out_tok_s"], 1), True),
            ("Req/s", lambda r: _n(r["req_s"], 2), True), ("Goodput req/s", lambda r: _n(r["goodput_req_s"], 2), True),
            ("TTFT p95 (ms)", lambda r: _n(r["ttft_p95"], 0), True), ("ITL p50 (ms)", lambda r: _n(r["itl_p50"], 1), True),
            ("ITL p95 (ms)", lambda r: _n(r["itl_p95"], 1), True), ("ITL p99 (ms)", lambda r: _n(r["itl_p99"], 1), True),
            ("Request mean (ms)", lambda r: _n(r["e2e_mean"], 0), True), ("Request p95 (ms)", lambda r: _n(r["e2e_p95"], 0), True),
            ("Imbalance", lambda r: _n(r["imbalance_mean"], 3), True), ("Remote share", lambda r: _n(r["remote_fraction"], 3), True),
            ("Dispatch GB", lambda r: _n((r["dispatch_bytes"] or 0) / 1e9 if r["dispatch_bytes"] is not None else None, 2), True),
            ("Peak GB", lambda r: _n(r["peak_mem_gb"], 2), True), ("GPU-h per M tok", lambda r: _n(r["gpu_h_per_m_out"], 2), True)]
    h = ['<div class="table-wrap"><table id="all-measures"><caption>Means over matched sets per arm and workload. '
         'Request p99 is in the CSV but not shown because 256 requests per set is below the p99 floor.</caption><thead><tr>']
    h += [f'<th scope="col" class="{"num" if n else ""}">{esc(l)}</th>' for l, _, n in cols]
    h.append("</tr></thead><tbody>")
    for r in rows:
        h.append(f'<tr data-model="{esc(r["model"])}" data-stage="{esc(r["stage"])}" data-workload="{esc(r["scenario"])}">' +
                 "".join(f'<td class="{"num" if n else ""}">{f(r)}</td>' for _, f, n in cols) + "</tr>")
    h.append("</tbody></table></div>")
    stages = sorted({r["stage"] for r in rows})
    work = sorted({r["scenario"] for r in rows})
    filt = ('<div class="filters"><label>Model<select data-filter="model"><option value="">All</option>'
            '<option value="qwen">Qwen3-30B-A3B</option><option value="mixtral">Mixtral-8x7B</option></select></label>'
            '<label>Stage<select data-filter="stage"><option value="">All</option>' +
            "".join(f'<option value="{s}">{s}</option>' for s in stages) + '</select></label>'
            '<label>Workload<select data-filter="workload"><option value="">All</option>' +
            "".join(f'<option value="{w}">{w}</option>' for w in work) + '</select></label>'
            '<span class="small muted" id="filter-count" aria-live="polite"></span></div>')
    stage_note = ('<p class="small muted">Stages: D_fixed and D_load = dispatch policies (fixed work; matched load). '
                  'M = placement and controllers. J = static or adaptive placement crossed with dispatch. Z = no copy slots. '
                  'X = Mixtral cross-check. Qwen and Mixtral rows are separate models and are never pooled.</p>')
    return filt + stage_note + "".join(h)


def gen_downloads(site):
    rows = site.get("downloads", [])
    figs = site.get("figures", [])
    h = ['<ul class="small">']
    for d in rows:
        h.append(f'<li><a href="data/downloads/{esc(d["file"])}" download>{esc(d["file"])}</a> '
                 f'<span class="muted">({d["bytes"] / 1024:,.0f} KB, sha256 {d["sha256"][:12]})</span></li>')
    h.append('<li><a href="data/site.json" download>site.json</a> <span class="muted">(everything this site shows, one file)</span></li>')
    h.append('<li><a href="data/replay/index.json" download>Replay event files</a> <span class="muted">(index; per-scenario files alongside)</span></li>')
    for s in (site.get("policy_replay") or {}).get("scenarios", []):
        h.append(f'<li><a href="data/replay/{esc(s["file"])}" download>{esc(s["file"])}</a> <span class="muted">({s["bytes"] / 1024:,.0f} KB, '
                 'per-policy assignment counts recomputed from the recorded routes)</span></li>')
    h.append("</ul><p class=\"small\">Figures (SVG and PNG): " + ", ".join(
        f'<a href="assets/figures/{esc(f["png"])}" download>{esc(f["id"])}</a>' for f in figs) + ".</p>")
    h.append('<p class="small muted">Downloads omit host labels and evidence paths. Per-item evaluation answers and raw '
             'per-block records are not published.</p>')
    return "".join(h)


def gen_manifest(site, root: Path):
    man = json.loads((root / "data" / "manifest.json").read_text()) if (root / "data" / "manifest.json").exists() else {}
    src = man.get("sources", {})
    rows = [dict(name=k, **v) for k, v in src.items()]
    return _table(rows, [("Name", lambda r: r["name"], False),
                         ("Dataset", lambda r: f'<a href="https://huggingface.co/datasets/{esc(r["repo"])}">{esc(r["repo"])}</a>', False),
                         ("Revision", lambda r: f'<code>{esc(r.get("revision", "")[:12])}</code>', False),
                         ("File", lambda r: f'<code>{esc(r.get("file", ""))}</code>', False),
                         ("License", lambda r: esc(r.get("license", "")), False), ("Rows", lambda r: f'{r.get("n", 0):,}', True)],
                  caption="Pinned public data sources (data/manifest.json); each file is checked against its sha256.")


def gen_data_issues(site):
    items = "".join(f"<li>{esc(x)}</li>" for x in site.get("data_issues", []))
    return f"<ul class=\"small\">{items}</ul>"


def gen_sealed_status(site):
    q = runs_by_model(site).get("qwen")
    if not q:
        return ""
    s = q["sealed"]
    sp = s.get("progress") or {}
    if s.get("decision") == "reject_invalid":
        return ('<span class="badge">Sealed evaluation: completed, rejected</span> '
                f'<span class="small muted">{esc(s["reason"])}</span>')
    if s.get("status") == "ok":
        return '<span class="badge badge-good">Sealed evaluation complete</span>'
    return (f'<span class="badge badge-pending">Sealed evaluation: pending</span> <span class="small muted">'
            f'{sp.get("sets_summarized", 0)} matched sealed sets summarized so far. {esc(s.get("reason", ""))}</span>')


def _badge(status):
    cls = {"rejected": "badge-bad", "pending": "badge-pending", "ok": "badge-good", "dev": "badge-dev"}.get(status, "")
    return cls


def gen_evidence(site):
    """Home page: what the evidence shows so far, one card per stage, each status read from the data."""
    R = runs_by_model(site)
    q = R.get("qwen") or {}
    vals = values(site)
    cards = []
    s = q.get("sealed") or {}
    sv = q.get("sealed_v1") or {}
    if s.get("decision") == "reject_invalid" and sv.get("status") == "ok":
        cards.append(
            '<div class="card evidence"><p class="ev-status"><span class="badge badge-bad">Completed, rejected</span></p>'
            '<h3>V1 sealed evaluation</h3>'
            f'<p>The predeclared sealed comparison ran to completion on {sv["n_pairs"]} held-out workload pairs. Its own '
            'correctness gate rejected it: the distributed model disagreed with a stock bfloat16 reference on '
            f'{vals.get("q_stock_flips", "pending")} top tokens, above the bound of {vals.get("q_stock_bound", "pending")}. '
            'So V1 claims no speedup.</p>'
            f'<p class="small muted">Descriptive only: the round-robin challenger took {sv["ratio_mean"]:.2f} times as long as '
            f'the static baseline on average ({sv["candidate_slower"]} of {sv["n_pairs"]} pairs slower). Quality was '
            f'non-inferior on {vals.get("v1_quality_ok", "pending")} of {vals.get("v1_quality_n", "pending")} benchmarks.</p></div>')
    elif s.get("status") == "pending":
        cards.append('<div class="card evidence"><p class="ev-status"><span class="badge badge-pending">Pending</span></p>'
                     f'<h3>V1 sealed evaluation</h3><p>{esc(s.get("reason", ""))}</p></div>')
    dg = (q.get("correctness") or {}).get("diagnostic") or {}
    if dg.get("status") == "ok":
        cards.append(
            '<div class="card evidence"><p class="ev-status"><span class="badge badge-good">Diagnostic complete</span></p>'
            f'<h3>Why V1 failed its check (outcome {esc((dg["outcome"] or "").split(" ")[0])})</h3>'
            f'<p>A later, separately predeclared diagnostic compared the distributed path with a float32 stock reference over '
            f'{dg["positions"]} positions: {dg["fp32_flips"]} top-token flips. The stock bfloat16 model alone changed '
            f'{dg["stock_backend_flips"]} top tokens when only its attention backend changed, so the original bfloat16 '
            'reference was too noisy to certify equivalence.</p>'
            '<p class="small muted">Separate evidence. It does not amend the frozen V1 decision, which stays rejected.</p></div>')
    ps = (site.get("pending_studies") or {}).get("dispatch") or {}
    prof = site.get("v2_profile") or {}
    st = "ok" if ps.get("status") == "ok" else "pending"
    cards.append(
        f'<div class="card evidence"><p class="ev-status"><span class="badge {_badge(st)}">'
        f'{"Complete" if st == "ok" else "In progress"}</span></p><h3>V2 dispatch research</h3>'
        '<p>V2 measures where the time of one MoE layer goes and tests cheaper dispatch decisions against the '
        'fastest simple policy. '
        + ('Development profiles are committed. ' if prof.get("status") == "ok" else '')
        + (esc(ps.get("reason", "")) if st != "ok" else 'See Results.') + '</p></div>')
    if "wf_imb" in vals and "wf_ratio" in vals:
        cards.append(
            '<div class="card evidence"><p class="ev-status"><span class="badge badge-dev">Development result</span></p>'
            '<h3>Balance is not speed here</h3>'
            f'<p>GPU water-fill dispatch made the busiest GPU\'s share {vals["wf_imb"]}% more even than hash dispatch, '
            f'yet the same fixed work took {vals["wf_ratio"]} times as long: deciding per token cost more than the '
            'waiting it removed on these GPU slices.</p></div>')
    return '<div class="grid-2 evidence-grid">' + "".join(cards) + "</div>"


def gen_hardware(site):
    rows = site.get("hardware") or []
    if not rows:
        return '<div class="pending-panel">Pending: no hardware record.</div>'
    tbl = _table(rows, [("Stage", lambda r: esc(r["stage"]), False), ("Model", lambda r: esc(r["model"] or ""), False),
                        ("GPU", lambda r: esc(r["gpu_model"]), False),
                        ("Partition", lambda r: f'MIG slice {esc(r["mig_profile"])}' if r["mig"] else "full GPU", False),
                        ("GPUs per run", lambda r: str(r["count"]) if r["count"] else '<span class="muted">n/a</span>', True)],
                 caption="As recorded in the result files: the GPU string of each run and the number of GPU processes (ranks).")
    t = site.get("v2_topology") or {}
    extra = ""
    if t.get("status") == "ok":
        items = []
        if t.get("devices"):
            items.append(f'{t["devices"]} MIG slices on {t["physical_cards"]} physical cards, '
                         f'{", ".join(f"{x:g}" for x in t["memory_gb"])} GB and {", ".join(str(x) for x in t["sm"])} SMs per slice.')
            items.append(f'Direct peer access between {t["peer_pairs"]} of {t["gpu_pairs"]} GPU pairs; all other traffic '
                         'between slices goes through host memory.')
        ops = [o for o in t.get("ops") or [] if o["op"] == "a2a" and o["name"].startswith("a2a_tokens")]
        if ops:
            items.append(f'NCCL {esc(t.get("nccl") or "")}, measured all_to_all on {t.get("world")} slices: ' + "; ".join(
                f'{o["bytes_per_rank"] / 1024:,.0f} KB per GPU in {o["ms"]:.3f} ms' for o in ops) + '.')
        extra = ('<h3 style="font-size:1rem;margin-top:16px">Measured properties of the V2 development slices</h3><ul class="small">'
                 + "".join(f"<li>{x}</li>" for x in items) + '</ul>'
                 '<p class="tiny muted">Source: the V2 hardware check (results/v2/dev/a0). Single node. No full-GPU or '
                 'multi-node measurements exist yet.</p>')
    return tbl + extra


def gen_sealed_v1(site):
    q = runs_by_model(site).get("qwen") or {}
    sv = q.get("sealed_v1") or {}
    if sv.get("status") != "ok":
        return f'<div class="pending-panel"><b>Pending: V1 sealed evaluation.</b> {esc(sv.get("reason", ""))}</div>'
    b, c = sv.get("baseline") or {}, sv.get("candidate") or {}
    arm = lambda a: f'{esc(a.get("placement", "?"))} placement, {esc(a.get("policy", "?"))} dispatch, {a.get("extra", "?")} extra slots'
    head = ('<p class="takeaway">Completed and rejected by its own correctness gate, so it establishes no speedup or slowdown. '
            'The timings below are descriptive.</p>' if sv["descriptive_only"] else '<p class="takeaway">Sealed comparison.</p>')
    intro = (f'<p class="small">Baseline: {arm(b)}. Challenger: {arm(c)} (a labeled diagnostic challenger, because no change '
             f'qualified in development). {sv["n_pairs"]} matched pairs on held-out test workloads. {esc(sv["note"])}</p>')
    tbl = _table(sv["classes"], [("Workload", lambda r: esc(r["workload"]), False), ("Pairs", lambda r: str(r["n"]), True),
                                 ("Time measure", lambda r: esc(r["time_metric"]), False),
                                 ("Baseline mean", lambda r: _n(r["baseline_mean"], 2), True),
                                 ("Challenger mean", lambda r: _n(r["candidate_mean"], 2), True),
                                 ("Mean ratio", lambda r: _n(r["ratio_mean"], 3), True),
                                 ("Range of ratios", lambda r: f'{r["ratio_min"]:.3f} to {r["ratio_max"]:.3f}', True),
                                 ("Challenger slower", lambda r: f'{r["candidate_slower"]} of {r["n"]}', True),
                                 ("ITL p95 ratio", lambda r: _n(r["itl_p95_ratio_mean"], 3), True)],
                 caption="Per-pair ratio of challenger to baseline, averaged over pairs. Above 1 means the challenger took longer.")
    qt = _table(sv["quality"], [("Benchmark", lambda r: esc(r["task"]), False), ("Items or tokens", lambda r: f'{r["n"]:,}', True),
                                ("Baseline", lambda r: _n(r["base"], 2 if r["key"] != "wikitext2_ppl_rel" else 4), True),
                                ("Challenger", lambda r: _n(r["cand"], 2 if r["key"] != "wikitext2_ppl_rel" else 4), True),
                                ("Difference", lambda r: (f'{r["diff_pp"]:+.2f} pp (95% interval {r["ci"][0]:+.2f} to {r["ci"][1]:+.2f})'
                                                          if "diff_pp" in r else f'{r["rel_pct"]:+.3f}% relative'), True),
                                ("Margin", lambda r: (f'{r["margin"]:+g} pp' if "diff_pp" in r else f'+{r["margin"] * 100:g}%') if r.get("margin") is not None else "n/a", True),
                                ("Verdict", lambda r: esc(r.get("verdict") or "n/a"), False)],
                caption="Sealed quality on the full test splits. Accuracy in percent; perplexity reported separately. HumanEval was not run.")
    return head + intro + tbl + qt


PHASE_GROUPS = (("Routing and decision", ("router", "info", "decide", "plan", "assign", "gather"), "#257de0"),
                ("Packing and host sync", ("pack", "recv_perm", "host_sync"), "#8a8a85"),
                ("all_to_all traffic", ("a2a_counts", "a2a_dispatch", "a2a_combine"), "#f47230"),
                ("Expert compute", ("compute",), "#00b894"),
                ("Weighted combine", ("combine",), "#6a4ce2"))


def _bucket_label(bk):
    if not re.match(r"t\d", bk):
        return f"{bk} (no tokens)" if bk == "idle" else bk
    return bk[1:].replace("-", " to ") + " tokens"


def _group_of(ph):
    return next((g for g, members, _ in PHASE_GROUPS if ph in members), "Other")


def gen_v2_profile(site):
    d = site.get("v2_profile") or {}
    if d.get("status") != "ok":
        return ('<div class="pending-panel"><b>Pending: per-layer time breakdown.</b> '
                f'{esc(d.get("reason", "No profiled run committed."))}</div>')
    arm = next((a for a in d["arms"] if a["arm"] == d["reference_arm"]), d["arms"][0] if d["arms"] else None)
    if not arm or not arm["buckets"]:
        return '<div class="pending-panel"><b>Pending: per-layer time breakdown.</b> The profile has no calls.</div>'
    colors = {g: c for g, _, c in PHASE_GROUPS}
    colors["Other"] = "#c9c9c4"
    W, lab, top, bh, gap = 760, 150, 34, 30, 16
    mx = max(b["total_ms"] for b in arm["buckets"])
    scale = (W - lab - 95) / mx
    svg = [f'<svg viewBox="0 0 {W} {top + len(arm["buckets"]) * (bh + gap) + 20}" width="100%" role="img" '
           f'aria-labelledby="v2p-title v2p-desc" class="v2-profile"><title id="v2p-title">Time per MoE layer call by phase group</title>'
           f'<desc id="v2p-desc">Stacked bars for the {esc(arm["arm"])} arm, one per batch size range: '
           + "; ".join(f'{b["bucket"]}: {b["total_ms"]:.2f} ms' for b in arm["buckets"]) + '.</desc>']
    y = top
    for b in arm["buckets"]:
        grp = {}
        for ph, ms in b["phases"].items():
            g = _group_of(ph)
            grp[g] = grp.get(g, 0) + ms
        svg.append(f'<text x="{lab - 8}" y="{y + bh / 2 + 5}" text-anchor="end" font-size="13">{_bucket_label(b["bucket"])}</text>')
        x = lab
        for g, _, _c in PHASE_GROUPS + (("Other", (), ""),):
            if g not in grp:
                continue
            w = grp[g] * scale
            svg.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w, 0.5):.1f}" height="{bh}" fill="{colors[g]}" '
                       f'stroke="#fff" stroke-width="1"><title>{esc(g)}: {grp[g]:.3f} ms</title></rect>')
            x += w
        svg.append(f'<text x="{x + 6:.1f}" y="{y + bh / 2 + 5}" font-size="13" font-weight="650">{b["total_ms"]:.2f} ms</text>')
        y += bh + gap
    svg.append("</svg>")
    legend = '<div class="legend-inline">' + "".join(
        f'<span><i style="background:{c}"></i>{esc(g)}</span>' for g, _, c in PHASE_GROUPS) + '</div>'
    phases = list(dict.fromkeys(p for b in arm["buckets"] for p in b["phases"]))
    rows = [dict(phase=p, group=_group_of(p), **{b["bucket"]: b["phases"].get(p) for b in arm["buckets"]}) for p in phases]
    cols = [("Phase", lambda r: esc(site.get("phase_labels", {}).get(r["phase"], r["phase"])), False),
            ("Group", lambda r: esc(r["group"]), False)]
    for b in arm["buckets"]:
        cols.append((f'{_bucket_label(b["bucket"])} (ms)', (lambda k: lambda r: _n(r[k], 3))(b["bucket"]), True))
    calls = ", ".join(f'{_bucket_label(b["bucket"])}: {b["calls"]:,} calls' for b in arm["buckets"])
    tbl = _table(rows, cols, caption=f"GPU time per MoE layer call, per phase. Calls per rank: {calls}.")
    return ('<p class="takeaway">Where one MoE layer call spends its GPU time, by how many tokens the call carries.</p>'
            f'<p class="small"><span class="badge badge-dev">Development measurement</span> {esc(d["gpu"] or "")}, '
            f'{d["world"]} slices, single profiled run of {d["n_requests"]} requests ({esc(d["scenario"] or "")} workload, '
            f'{esc(d["split"] or "")} split), arm {esc(arm["arm"])} (primary dispatch on the V1 path). {esc(d["unit"])}. '
            'Not a policy comparison: V2 policy comparisons are pending.</p>'
            + "".join(svg) + legend + _details("Data table", tbl) +
            f'<p class="tiny muted">Source: <code>{esc(d["source"])}</code>.</p>')


def gen_pending_studies(site):
    out = []
    for key in ("dispatch", "external"):
        s = (site.get("pending_studies") or {}).get(key) or {}
        if s.get("status") == "ok":
            out.append(f'<div class="panel"><b>{esc(s["title"])}:</b> summary committed.</div>')
        else:
            out.append(f'<div class="pending-panel"><b>Pending: {esc(s.get("title", key))}.</b> {esc(s.get("reason", ""))}</div>')
    return "".join(out)


GENERATORS = {"evidence": gen_evidence, "hardware": gen_hardware, "sealed_v1": gen_sealed_v1,
              "v2_profile": gen_v2_profile, "pending_studies": gen_pending_studies,
              "headline": gen_headline, "q1": gen_q1, "q2": gen_q2, "q3": gen_q3, "q4": gen_q4, "q5": gen_q5,
              "q6": gen_q6, "all_measures": gen_all_measures, "downloads": gen_downloads,
              "data_issues": gen_data_issues, "sealed_status": gen_sealed_status}


def render(html_text: str, site: dict, root: Path) -> str:
    vals = values(site)

    def gen(m):
        name = m.group(1)
        if name == "manifest":
            return gen_manifest(site, root)
        try:
            return GENERATORS[name](site)
        except Exception as e:  # noqa: BLE001  a missing input must not break the whole site
            return f'<div class="pending-panel">Pending: this section could not be built from the current data ({esc(type(e).__name__)}).</div>'

    out = re.sub(r"<!--#gen (\w+)-->", gen, html_text)
    out = re.sub(r"\{\{v:(\w+)\}\}", lambda m: vals.get(m.group(1), '<span class="badge badge-pending">pending</span>'), out)
    out = re.sub(r"\{\{i:([^|}]+)\|([^}]+)\}\}", lambda m: info(m.group(1), m.group(2)), out)
    out = re.sub(r"\{\{t:([^|}]+)\|([^}]+)\}\}", lambda m: f'<span class="term">{m.group(1)}</span>' + info(m.group(1), m.group(2)), out)
    out = re.sub(r"\\\((.+?)\\\)", _inline_math, out)
    return out


def _plain_tex(t):
    t = re.sub(r"\\(mathrm|text|operatorname)\{([^}]*)\}", r"\2", t)
    t = t.replace("\\,", " ").replace("\\;", " ").replace("\\", "")
    return t.replace("{", "").replace("}", "")


def _inline_math(m):
    tex = html.unescape(m.group(1))
    return (f'<span class="math inline" data-tex="{esc(tex)}"><span class="math-fallback">{esc(_plain_tex(tex))}</span></span>')
