"""Static result figures for the website (SVG + PNG), generated from the site data built by ``site_data``.

Every plotted number is stored next to the figure (``data`` rows), so tests can check plotted values against the
source tables. Colors follow the validated reference palette (light mode; static images need one mode):
slot 1 blue #257de0, slot 2 orange #f47230, slot 3 aqua #00b894. Reference lines are dashed secondary ink.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK, "xtick.labelsize": 9.5, "ytick.labelsize": 10, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "svg.fonttype": "none", "legend.frameon": False,
    "legend.fontsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "svg.hashsalt": "expertflow", "path.simplify": True,
})


def _save(fig, out: Path, fid: str):
    out.mkdir(parents=True, exist_ok=True)
    svg, png = out / f"{fid}.svg", out / f"{fid}.png"
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None, "Creator": "ExpertFlow site_figures"})
    fig.savefig(png, dpi=200, bbox_inches="tight", metadata={"Software": "ExpertFlow site_figures"})
    plt.close(fig)
    return svg.name, png.name


def _ref(ax, x=None, y=None, label=None, where="top"):
    if x is not None:
        ax.axvline(x, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        if label:
            ax.annotate(label, (x, 0.0), xycoords=("data", "axes fraction"), xytext=(4, 4),
                        textcoords="offset points", fontsize=8.5, color=INK2, va="bottom", ha="left")
    if y is not None:
        ax.axhline(y, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        if label:
            ax.annotate(label, (1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                        textcoords="offset points", fontsize=8.5, color=INK2, ha="right", va="bottom")


def _dotci(ax, labels, vals, lo, hi, color=S1, fmt="{:+.1f}%", label_vals=True):
    ys = list(range(len(labels)))[::-1]
    for y, v, a, b in zip(ys, vals, lo, hi):
        if a is not None and b is not None:
            ax.plot([a, b], [y, y], color=color, lw=2, solid_capstyle="round", alpha=0.55, zorder=2)
        ax.plot([v], [y], "o", ms=8, color=color, mec=SURF, mew=2, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    if label_vals:
        x0, x1 = ax.get_xlim()
        pad = (x1 - x0) * 0.015
        for y, v, b in zip(ys, vals, hi):
            ax.annotate(fmt.format(v), ((b if b is not None else v) + pad, y), fontsize=8.5, color=INK,
                        va="center", ha="left")
    return ys


def _pad_xlim(ax, frac_right=0.16, frac_left=0.04):
    x0, x1 = ax.get_xlim()
    w = x1 - x0
    ax.set_xlim(x0 - w * frac_left, x1 + w * frac_right)


ORDER_D = ["hash", "primary", "local", "round_robin", "greedy", "waterfill-global", "waterfill-local", "waterfill-stale"]


def fig_dispatch_time(run, out):
    rows = [r for r in run["development"]["dispatch"]]
    budgets = sorted({r["budget"] for r in rows})
    fig, axes = plt.subplots(1, len(budgets), figsize=(10, 3.8), sharey=True, constrained_layout=True)
    axes = axes if len(budgets) > 1 else [axes]
    data = []
    for ax, bud in zip(axes, budgets):
        rs = sorted([r for r in rows if r["budget"] == bud], key=lambda r: ORDER_D.index(r["policy"]) if r["policy"] in ORDER_D else 99)
        vals = [r["time_gain_pct"] for r in rs]
        lo = [r["time_gain_lo"] for r in rs]
        hi = [r["time_gain_hi"] for r in rs]
        ax.set_xlim(min(lo + vals) - 5, max(hi + vals) + 5)
        _ref(ax, x=0, label="hash")
        _pad_xlim(ax)
        _dotci(ax, [r["label"] for r in rs], vals, lo, hi)
        ax.set_title(f"{bud} extra copy slots")
        ax.set_xlabel("Fixed-work time saved vs hash (%)  ·  right is faster")
        for r in rs:
            data.append(dict(budget=bud, policy=r["policy"], time_gain_pct=r["time_gain_pct"],
                             ci_lo=r["time_gain_lo"], ci_hi=r["time_gain_hi"], n_sets=r["n_sets"], qualifies=r["qualifies"]))
    fs = _save(fig, out, "dispatch-time")
    worst = min(data, key=lambda d: d["time_gain_pct"])
    best = max(data, key=lambda d: d["time_gain_pct"])
    return dict(id="dispatch-time", question="What actually helped?", files=fs, data=data,
                title="Dispatch policies against hash dispatch (Qwen, development)",
                takeaway=("Only ignoring the copies (primary) was faster than hash. Every GPU water-fill variant roughly "
                          "doubled the time, and round robin and local first were 5 to 7 percent slower."),
                alt=(f"Dot chart with 95 percent intervals of fixed-work time saved versus hash dispatch for 7 policies at 16 "
                     f"and 32 extra slots. Best: {best['policy']} at {best['budget']} slots, {best['time_gain_pct']:+.1f} "
                     f"percent. Worst: {worst['policy']} at {worst['budget']} slots, {worst['time_gain_pct']:+.1f} percent. "
                     "All water-fill and greedy variants are between minus 94 and minus 124 percent."),
                source="results/summary/<run>/frozen.json stages.D[budget].comparisons[*].time_gain",
                units="percent of hash fixed-work time; 3 matched sets per comparison; paired bootstrap 95% interval")


def fig_imbalance_vs_time(run, out):
    rs = [r for r in run["development"]["dispatch"] if r["budget"] == 16]
    rs.sort(key=lambda r: ORDER_D.index(r["policy"]) if r["policy"] in ORDER_D else 99)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, constrained_layout=True)
    labels = [r["label"] for r in rs]
    a, b = axes
    v = [r["imbalance_change_pct"] for r in rs]
    lo, hi = [r["imbalance_change_pct_lo"] for r in rs], [r["imbalance_change_pct_hi"] for r in rs]
    a.set_xlim(min(lo) - 3, max(hi) + 3)
    _ref(a, x=0, label="hash")
    _pad_xlim(a)
    _dotci(a, labels, v, lo, hi, color=S3)
    a.set_title("Busiest-GPU imbalance change")
    a.set_xlabel("Change vs hash (%)  ·  left is more even")
    v2 = [r["time_gain_pct"] for r in rs]
    lo2, hi2 = [r["time_gain_lo"] for r in rs], [r["time_gain_hi"] for r in rs]
    b.set_xlim(min(lo2) - 5, max(hi2) + 5)
    _ref(b, x=0, label="hash")
    _pad_xlim(b)
    _dotci(b, labels, v2, lo2, hi2, color=S1)
    b.set_title("Fixed-work time saved")
    b.set_xlabel("Saved vs hash (%)  ·  right is faster")
    fs = _save(fig, out, "imbalance-vs-time")
    data = [dict(policy=r["policy"], imbalance_change_pct=r["imbalance_change_pct"], time_gain_pct=r["time_gain_pct"])
            for r in rs]
    wf = next((r for r in rs if r["policy"] == "waterfill-global"), None)
    return dict(id="imbalance-vs-time", question="Where did time go?", files=fs, data=data,
                title="More even work did not mean faster serving (Qwen, 16 extra slots, development)",
                takeaway=("GPU water-fill made the busiest GPU's load more even but took about twice as long, because "
                          "deciding where each token goes costs more than the waiting it removes on these GPUs."),
                alt=("Two dot charts sharing policy rows. Left: busiest-GPU imbalance change versus hash; right: fixed-work "
                     "time saved versus hash. " + (f"GPU water-fill (global) reduced imbalance by "
                     f"{-wf['imbalance_change_pct']:.1f} percent but saved {wf['time_gain_pct']:+.1f} percent time, "
                     "meaning it was slower. " if wf else "") + "Primary increased imbalance yet was the fastest."),
                source="frozen.json stages.D['16'].comparisons[*].imbalance_change_pct and time_gain",
                units="percent; 3 matched sets; paired bootstrap 95% interval")


def fig_placement(run, out):
    rs = sorted(run["development"]["placement"], key=lambda r: r["time_gain_pct"], reverse=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.4), constrained_layout=True)
    v, lo, hi = [r["time_gain_pct"] for r in rs], [r["time_gain_lo"] for r in rs], [r["time_gain_hi"] for r in rs]
    ax.set_xlim(min(lo) - 0.5, max(hi) + 0.5)
    _ref(ax, x=0, label="prefix-fit")
    _pad_xlim(ax, 0.2)
    _dotci(ax, [r["label"] for r in rs], v, lo, hi, fmt="{:+.2f}%")
    ax.set_xlabel("Fixed-work time saved vs prefix-fit placement (%)  ·  right is faster")
    fs = _save(fig, out, "placement-time")
    data = [dict(policy=r["policy"], time_gain_pct=r["time_gain_pct"], ci_lo=r["time_gain_lo"], ci_hi=r["time_gain_hi"],
                 n_sets=r["n_sets"]) for r in rs]
    return dict(id="placement-time", question="What actually helped?", files=fs, data=data,
                title="Placement choices and controllers against prefix-fit placement (Qwen, development)",
                takeaway="Every placement and controller variant was within about 2 percent of the static prefix-fit placement; none qualified.",
                alt="Dot chart with 95 percent intervals for six placement variants, all between about minus 2 and plus 0 percent time saved versus prefix-fit placement.",
                source="frozen.json stages.M.comparisons[*].time_gain", units="percent; 15 matched sets; paired bootstrap 95% interval")


def fig_tails(run, out):
    rs = [r for r in run["development"]["dispatch"] if r["budget"] == 16]
    rs.sort(key=lambda r: ORDER_D.index(r["policy"]) if r["policy"] in ORDER_D else 99)
    metrics = [("itl_p95_degradation", "Time between tokens, p95"), ("itl_p99_degradation", "Time between tokens, p99"),
               ("e2e_p95_degradation", "Request time, p95"), ("ttft_p95_degradation", "Time to first token, p95")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True, constrained_layout=True)
    data = []
    for ax, (m, title) in zip(axes, metrics):
        v = [r[m] for r in rs]
        lo, hi = [r[m + "_lo"] for r in rs], [r[m + "_hi"] for r in rs]
        ax.set_xlim(min(lo) - 8, max(hi) + 8)
        _ref(ax, x=0)
        if m.startswith("itl"):
            _ref(ax, x=2)
        _pad_xlim(ax, 0.28)
        _dotci(ax, [r["label"] for r in rs], v, lo, hi, color=S2, fmt="{:+.0f}%")
        ax.set_title(title + (" (limit +2%)" if m.startswith("itl") else ""))
        ax.set_xlabel("Change vs hash (%)  ·  left is better")
        for r in rs:
            data.append(dict(policy=r["policy"], metric=m, value=r[m], ci_lo=r[m + "_lo"], ci_hi=r[m + "_hi"]))
    fs = _save(fig, out, "tail-latency")
    return dict(id="tail-latency", question="Who waits the longest?", files=fs, data=data,
                title="Tail latency change against hash dispatch at matched load (Qwen, 16 extra slots, development)",
                takeaway="Water-fill and exact greedy roughly doubled tail latency. Primary was the only policy with lower tails than hash on every measure.",
                alt=("Four dot charts sharing policy rows: change versus hash in p95 and p99 time between tokens, p95 request "
                     "time and p95 time to first token. Water-fill variants are between plus 29 and plus 160 percent; primary "
                     "is below zero on p95 measures. The 2 percent limit for token-gap tails is marked."),
                source="frozen.json stages.D['16'].comparisons[*].{itl,e2e,ttft}_p9x_degradation",
                units="percent change of per-set percentile; 9 sets for tails; paired bootstrap 95% interval")


def fig_phases(runs, out):
    rs = [r for r in runs if r["calibration"].get("status") == "ok"]
    fig, axes = plt.subplots(1, len(rs), figsize=(11, 4.2), sharey=True, constrained_layout=True)
    axes = axes if len(rs) > 1 else [axes]
    phases = ["router", "info", "decide", "pack", "a2a_counts", "a2a_dispatch", "compute", "a2a_combine", "combine"]
    from .site_data import PHASE_LABEL
    data = []
    for ax, run in zip(axes, rs):
        cal = {p["run"]: p for p in run["calibration"]["phases"]}
        a, b = cal.get("fixed/primary"), cal.get("fixed/round_robin")
        ys = list(range(len(phases)))[::-1]
        h = 0.36
        ax.barh([y + h / 2 + 0.02 for y in ys], [a[p] for p in phases], height=h, color=S1, label="Primary", zorder=2)
        ax.barh([y - h / 2 - 0.02 for y in ys], [b[p] for p in phases], height=h, color=S2, label="Round robin", zorder=2)
        ax.set_yticks(ys)
        ax.set_yticklabels([PHASE_LABEL[p] for p in phases])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        name = "Qwen3-30B-A3B, 8 slices" if run["model_key"] == "qwen" else "Mixtral-8x7B, 4 slices"
        ax.set_title(name)
        ax.set_xlabel("Mean time per MoE layer step (ms)")
        mx = max(max(a[p], b[p]) for p in phases)
        ax.set_xlim(0, mx * 1.22)
        for y, p in zip(ys, phases):
            if p == "decide":
                ax.annotate(f"{a[p]:.2f} vs {b[p]:.2f}", (max(a[p], b[p]) + mx * 0.02, y), fontsize=8.5, color=INK, va="center")
        for p in phases:
            data.append(dict(model=run["model_key"], phase=p, primary_ms=a[p], round_robin_ms=b[p]))
    axes[0].legend(loc="lower right")
    fs = _save(fig, out, "layer-phases")
    q = next((d for d in data if d["model"] == "qwen" and d["phase"] == "decide"), None)
    return dict(id="layer-phases", question="Where did time go?", files=fs, data=data,
                title="Where one MoE layer spends its time (calibration, fixed workload)",
                takeaway=("Choosing a copy per token adds time to the dispatch decision on every layer, while expert compute "
                          "barely changes. Timers are shown side by side, not stacked, because some overlap."),
                alt=("Grouped horizontal bars of mean milliseconds per MoE layer step for nine phases, primary versus round "
                     "robin dispatch, for Qwen and Mixtral. " + (f"Qwen dispatch decision: {q['primary_ms']:.2f} ms primary "
                     f"versus {q['round_robin_ms']:.2f} ms round robin. " if q else "") + "Expert compute is about 1 to 1.8 ms."),
                source="results/summary/<run>/calibration.json ['fixed/primary'|'fixed/round_robin'].moe.phase_ms[*].mean",
                units="ms per layer step, mean over all layers and steps of one calibration run (Qwen 18,240 layer steps)")


def fig_payback(runs, out):
    rs = [r for r in runs if r.get("payback")]
    fig, axes = plt.subplots(1, len(rs), figsize=(11, 3.6), constrained_layout=True)
    axes = axes if len(rs) > 1 else [axes]
    data = []
    for ax, run in zip(axes, rs):
        pb = run["payback"]
        xs = [p[0] for p in pb["points"]]
        ys = [p[1] / 1000 for p in pb["points"]]
        ax.plot(xs, ys, color=S1, lw=2, solid_capstyle="round", zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_compact))
        _ref(ax, y=0, label="break-even")
        ax.axvline(pb["persistence_steps"], color=AXIS, lw=1, zorder=1)
        ax.annotate(f"busy experts stay busy\nfor about {pb['persistence_steps']} steps", (pb["persistence_steps"], 0.62),
                    xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset points", fontsize=8.5, color=INK2)
        ax.plot([pb["persistence_steps"]], [pb["net_at_persistence_ms"] / 1000], "o", ms=8, color=S1, mec=SURF, mew=2, zorder=4)
        ax.annotate(f"{pb['net_at_persistence_ms'] / 1000:.2f} s at {pb['persistence_steps']} steps",
                    (pb["persistence_steps"], pb["net_at_persistence_ms"] / 1000),
                    xytext=(6, 8), textcoords="offset points", fontsize=8.5, color=INK)
        ax.plot([pb["break_even_steps"]], [0], "o", ms=8, color=S1, mec=SURF, mew=2, zorder=4)
        ax.annotate(f"pays back after\n{pb['break_even_steps']:,} steps", (pb["break_even_steps"], 0), xytext=(-8, -30),
                    textcoords="offset points", fontsize=8.5, color=INK, ha="right")
        name = "Qwen3-30B-A3B" if run["model_key"] == "qwen" else "Mixtral-8x7B"
        ax.set_title(f"{name}: one move")
        ax.set_xlabel("Decode steps after the move (log scale)")
        ax.set_ylabel("Net time saved (s)")
        data.append(dict(model=run["model_key"], move_ms=pb["move_ms"], per_step_saving_ms=pb["per_step_saving_ms"],
                         break_even_steps=pb["break_even_steps"], persistence_steps=pb["persistence_steps"],
                         net_at_persistence_ms=pb["net_at_persistence_ms"]))
    fs = _save(fig, out, "payback")
    q = data[0] if data else None
    return dict(id="payback", question="Where did time go?", files=fs, data=data,
                title="Would moving a copy pay for itself? (derived from calibration measurements)",
                takeaway=("A measured move costs about 2 seconds of stall, and the predicted saving is under a thousandth of a "
                          "millisecond per step, so a move would need millions of steps to pay back. Busy experts change long "
                          "before that, so the controller keeps the map unchanged."),
                alt=("Line charts of net time saved after one expert-copy move versus decode steps on a log scale, for Qwen and "
                     "Mixtral. Each curve starts at minus the measured move cost and stays below zero far past the measured "
                     "demand persistence of about 128 steps" + (f"; Qwen is at {q['net_at_persistence_ms'] / 1000:.2f} s there" if q else "") + "."),
                source="calibration.json move_ms, per_step_saving_ms, H, persistence",
                units="derived: net = steps x measured per-step saving minus measured move stall")


def fig_shadow(run, out):
    rows = run["development"]["payback_vs_shadow"]
    scen = ["fixed", "stable", "shift", "burst", "reversal"]
    scen = [s for s in scen if any(r["scenario"] == s for r in rows)]
    fig, ax = plt.subplots(figsize=(7.5, 3.2), constrained_layout=True)
    ys = list(range(len(scen)))[::-1]
    for y, s in zip(ys, scen):
        v = [r["saved_s"] for r in rows if r["scenario"] == s]
        ax.plot(v, [y] * len(v), "o", ms=8, color=S1, mec=SURF, mew=2, zorder=3)
        m = sum(v) / len(v)
        ax.plot([m, m], [y - 0.3, y + 0.3], color=INK, lw=2, zorder=4)
    _ref(ax, x=0, label="no difference")
    ax.set_yticks(ys)
    ax.set_yticklabels(scen)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Time saved by the active controller vs its no-move shadow (s)  ·  bar = mean")
    fs = _save(fig, out, "controller-shadow")
    tot = sum(r["saved_s"] for r in rows)
    return dict(id="controller-shadow", question="Where did time go?", files=fs, data=rows,
                title="Realized payback: active controller vs a matched no-move replay (Qwen, development)",
                takeaway=f"Across {len(rows)} sets the controller saved {tot:+.1f} s in total; differences are within run-to-run noise.",
                alt=(f"Strip chart of seconds saved per set by the conservative controller versus its shadow, {len(rows)} sets in "
                     "five workloads, values between about minus 3.7 and plus 1.8 seconds, centered near zero."),
                source="frozen.json stages.M.payback_vs_shadow[*].saved_s",
                units="seconds per set; one point per set; the number of moves was not recorded in these rows")


def fig_flips(runs, out):
    rs = [r for r in runs if r["correctness"].get("status") == "ok"]
    fig, axes = plt.subplots(1, len(rs), figsize=(11, 3.4), constrained_layout=True)
    axes = axes if len(rs) > 1 else [axes]
    nice = {"ep_primary_vs_stock_hf": "Distributed primary vs stock model", "hash_vs_ep_primary": "Hash vs primary",
            "round_robin_vs_ep_primary": "Round robin vs primary", "local_vs_ep_primary": "Local first vs primary",
            "waterfill_vs_ep_primary": "Water-fill vs primary", "greedy_vs_ep_primary": "Greedy vs primary"}
    data = []
    for ax, run in zip(axes, rs):
        cs = run["correctness"]["checks"]
        ys = list(range(len(cs)))[::-1]
        ax.barh(ys, [c["flips"] for c in cs], height=0.42, color=S1, zorder=2)
        bound = cs[0]["flip_bound"]
        _ref(ax, x=bound, label=f"bound {bound:g}")
        floor = run["correctness"]["floor"].get("flips")
        for y, c in zip(ys, cs):
            ax.annotate(f"{c['flips']}" + ("" if c["ok"] else "  over bound"), (c["flips"] + 0.3, y), fontsize=8.5,
                        color=INK, va="center")
            data.append(dict(model=run["model_key"], check=c["name"], flips=c["flips"], bound=c["flip_bound"], ok=c["ok"], n=c["n"]))
        ax.set_yticks(ys)
        ax.set_yticklabels([nice.get(c["name"], c["name"]) for c in cs])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(max(c["flips"] for c in cs), bound) * 1.35)
        name = "Qwen3-30B-A3B" if run["model_key"] == "qwen" else "Mixtral-8x7B"
        ax.set_title(f"{name}: {cs[0]['n']} positions, noise floor {floor}")
        ax.set_xlabel("Top-1 changes that are not near-ties")
    fs = _save(fig, out, "equivalence-flips")
    return dict(id="equivalence-flips", question="Did answers change?", files=fs, data=data,
                title="Next-token agreement on identical inputs (teacher-forced)",
                takeaway=("Every copy-choosing policy stayed within the bound set from the measured bf16 batching noise. "
                          "The distributed Qwen path against the stock model did not (21 flips, bound 17.08), so that check "
                          "is reported as not verified; a later diagnostic explains why without changing that result."),
                alt=("Horizontal bars of non-tie top-1 flips per comparison with the bound 17.08 marked. Qwen: distributed "
                     "primary versus stock model 21 (over the bound); replica policies 6 to 10. Mixtral: replica policies 4 to 7."),
                source="results/summary/<run>/equivalence.json verdict.checks",
                units="count of positions where the top-1 token differs and is not a near-tie")


def fig_quality(run, out):
    q = run["quality_dev"].get("paired") or {}
    margins = run["quality_dev"].get("margins") or {}
    tasks = [("mmlu_acc_pp", "MMLU accuracy", "mmlu_acc_pp"), ("hellaswag_acc_pp", "HellaSwag accuracy", "hellaswag_acc_pp"),
             ("hellaswag_accnorm_pp", "HellaSwag accuracy (normalized)", "hellaswag_acc_pp"),
             ("gsm8k_em_pp", "GSM8K exact match", "gsm8k_em_pp")]
    tasks = [t for t in tasks if t[0] in q]
    fig, ax = plt.subplots(figsize=(7.5, 2.9), constrained_layout=True)
    labels = [f"{t[1]} (n={q[t[0]]['n']})" for t in tasks]
    v = [q[t[0]]["diff_pp"] for t in tasks]
    lo, hi = [q[t[0]]["ci"][0] for t in tasks], [q[t[0]]["ci"][1] for t in tasks]
    ax.set_xlim(min(lo + [margins.get("gsm8k_em_pp", -2)]) - 0.5, max(hi) + 0.5)
    _ref(ax, x=0)
    _pad_xlim(ax, 0.18)
    ys = _dotci(ax, labels, v, lo, hi, fmt="{:+.2f} pp")
    for y, t in zip(ys, tasks):
        m = margins.get(t[2])
        if m is not None:
            ax.plot([m, m], [y - 0.32, y + 0.32], color=INK2, lw=1.5, ls=(0, (3, 2)), zorder=1)
    ax.set_xlabel("Selected policy minus hash (percentage points)  ·  short dashes = predeclared margin")
    fs = _save(fig, out, "quality-dev")
    data = [dict(task=t[0], diff_pp=q[t[0]]["diff_pp"], ci_lo=q[t[0]]["ci"][0], ci_hi=q[t[0]]["ci"][1], n=q[t[0]]["n"],
                 margin_pp=margins.get(t[2])) for t in tasks]
    return dict(id="quality-dev", question="Did answers change?", files=fs, data=data,
                title="Task quality, selected policy vs hash dispatch (Qwen, development subsets)",
                takeaway="All differences sit inside the predeclared margins; the subsets are small, so these are screening checks, not the sealed result.",
                alt="Dot chart of paired accuracy differences in percentage points with 95 percent intervals for MMLU (minus 0.25), HellaSwag (0.0 and minus 1.0 normalized) and GSM8K (plus 1.04), with margins of minus 1 or minus 2 marked.",
                source="results/summary/<run>/quality_dev.json paired", units="percentage points; paired bootstrap 95% interval")


def fig_mixtral(run, out):
    rows = run.get("cross_check") or []
    arms = ["X-noreplica", "X-dispatch", "X-joint"]
    nice = {"X-noreplica": "No copies (primary)", "X-dispatch": "Water-fill dispatch", "X-joint": "Water-fill + controller"}
    scen = sorted({r["scenario"] for r in rows})
    fig, axes = plt.subplots(1, len(scen), figsize=(10, 2.9), sharey=True, constrained_layout=True)
    axes = axes if len(scen) > 1 else [axes]
    data = []
    for ax, s in zip(axes, scen):
        ys = list(range(len(arms)))[::-1]
        allv = [r["change_pct"] for r in rows if r["scenario"] == s]
        for y, a in zip(ys, arms):
            v = [r["change_pct"] for r in rows if r["scenario"] == s and r["arm"] == a]
            if not v:
                continue
            ax.plot(v, [y] * len(v), "o", ms=8, color=S1, mec=SURF, mew=2, zorder=3)
            m = sum(v) / len(v)
            ax.plot([m, m], [y - 0.3, y + 0.3], color=INK, lw=2, zorder=4)
            ax.annotate(f"mean {m:+.1f}%", (max(v), y), xytext=(8, 0), textcoords="offset points", fontsize=8.5, va="center")
            data.append(dict(scenario=s, arm=a, mean_change_pct=round(m, 4), n_sets=len(v), values=v))
        _ref(ax, x=0, label="hash")
        ax.set_xlim(min(allv) - 5, max(allv) + 25)
        ax.set_yticks(ys)
        ax.set_yticklabels([nice[a] for a in arms])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{s.capitalize()} workload")
        ax.set_xlabel("Time change vs hash (%)  ·  left is faster")
    fs = _save(fig, out, "mixtral-cross-check")
    return dict(id="mixtral-cross-check", question="What actually helped?", files=fs, data=data,
                title="Cross-architecture check: Mixtral-8x7B on 4 slices (separate model, never pooled with Qwen)",
                takeaway="The same pattern held on Mixtral: water-fill dispatch was slower than hash, and ignoring the copies was not slower.",
                alt="Strip charts of per-set percent time change versus hash for three Mixtral arms in fixed and shift workloads, with means marked.",
                source="results/summary/<mixtral run>/sets.csv stage X, elapsed_s paired by set",
                units="percent change per matched set; one point per set")


def fig_goodput(run, out):
    rows = [r for r in run["arms"]["D_load"] if r["extra"] == "16"]
    scen = sorted({r["scenario"] for r in rows})
    fig, axes = plt.subplots(1, len(scen), figsize=(10, 3.4), sharey=True, constrained_layout=True)
    axes = axes if len(scen) > 1 else [axes]
    data = []
    for ax, s in zip(axes, scen):
        rs = [r for r in rows if r["scenario"] == s]
        key = lambda r: ORDER_D.index(_pol(r)) if _pol(r) in ORDER_D else 99  # noqa: E731
        rs.sort(key=key)
        rs = [r for r in rs if _pol(r) == "hash"] + [r for r in rs if _pol(r) != "hash"]
        ys = list(range(len(rs)))[::-1]
        ax.barh(ys, [r["slo_attainment"] * 100 for r in rs], height=0.5, color=S1, zorder=2)
        for y, r in zip(ys, rs):
            ax.annotate(f"{r['slo_attainment'] * 100:.0f}%", (r["slo_attainment"] * 100 + 1.5, y), fontsize=8.5, va="center")
            data.append(dict(scenario=s, arm=r["arm"], slo_attainment=r["slo_attainment"], goodput_req_s=r["goodput_req_s"],
                             n_sets=r["n_sets"], rate_req_s=r["rate_req_s"]))
        from .site_data import POLICY_LABEL
        ax.set_yticks(ys)
        ax.set_yticklabels([POLICY_LABEL.get(_pol(r), _pol(r)) for r in rs])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 115)
        rate = rs[0]["rate_req_s"] if rs else None
        ax.set_title(f"{s.capitalize()} workload, {rate:.2f} requests/s")
        ax.set_xlabel("Requests meeting every service target (%)")
    fs = _save(fig, out, "on-time")
    return dict(id="on-time", question="How many requests finish on time?", files=fs, data=data,
                title="Share of requests that met the service targets at one matched load (Qwen, 16 extra slots, development)",
                takeaway="Hash, primary, round robin and local first kept most requests on time; the water-fill variants missed the targets for nearly every request.",
                alt="Horizontal bars of the percent of requests meeting all service targets per dispatch policy, for the shift and stable workloads at 3.34 requests per second.",
                source="results/summary/<run>/sets.csv stage D, slo_attainment and goodput_req_s, mean over sets",
                units="percent of requests; mean over matched sets (3 per arm and workload)")


def _compact(v, _pos=None):
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= div:
            return f"{v / div:g}{suf}"
    return f"{v:g}"


def _pol(r):
    return r["policy"] + ("-" + r["info"] if r["policy"] == "waterfill" and r.get("info") else "")


def make_figures(site_data, out: Path):
    out = Path(out)
    runs = list(site_data["runs"].values())
    qwen = next((r for r in runs if r["model_key"] == "qwen"), None)
    mix = next((r for r in runs if r["model_key"] == "mixtral"), None)
    figs = []
    if qwen and qwen["development"].get("status") == "ok":
        figs += [fig_dispatch_time(qwen, out), fig_imbalance_vs_time(qwen, out), fig_tails(qwen, out),
                 fig_placement(qwen, out), fig_shadow(qwen, out), fig_goodput(qwen, out)]
    figs.append(fig_phases([r for r in (qwen, mix) if r], out))
    figs.append(fig_payback([r for r in (qwen, mix) if r], out))
    figs.append(fig_flips([r for r in (qwen, mix) if r], out))
    if qwen and qwen["quality_dev"].get("paired"):
        figs.append(fig_quality(qwen, out))
    if mix and mix.get("cross_check"):
        figs.append(fig_mixtral(mix, out))
    for f in figs:
        f["svg"], f["png"] = f.pop("files")
    return figs
