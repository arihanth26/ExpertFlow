"""V3-C: pre-registered freeze and held-out evaluation of fixed-capacity execution (see PREREGISTRATION_V3.md).

The rule below was committed before any fixedcap arm ran on held-out prompts. Selection reads only the V3
development run (v3fc-* blocks on the development split); the held-out pool is the V2-C pool (data/v2c),
which no fixedcap design or tuning step has read, sampled with seeds disjoint from V2-C's.

    python -m expertflow.v3.plans_v3c freeze   --dev-run RUN_FC --out RUN_FC/frozen_v3.draft.json
    python -m expertflow.v3.plans_v3c finalize --draft RUN_FC/frozen_v3.draft.json --fresh data/v2c --c-run RUN_V3C --plans plans/v3c
    python -m expertflow.v3.plans_v3c analyze  --c-run RUN_V3C

finalize writes <C run>/frozen_v3.json; every V3-C block carries its sha256 and names it in ``frozen_file``,
so the held-out guard (expertflow/v2/profile_run.verify_freeze) refuses to run a block without it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..plans import QWEN
from ..v2.plans_v2 import shard
from ..v2.plans_v2c import _arm_key, _boot_ci, verdict
from .plans_fc import arms as fc_arms

# --------------------------------------------------------------------------------------------- rule
BASELINE = "v1-primary"                 # primary comparison, as in V2-C
SECONDARY = "v2-primary-auto"           # the frozen V2 arm
MAX_WORST = 1.02                        # worst per-scenario development geometric mean ratio
TIE = 0.005                             # geometric means within 0.5 percent count as tied
PREFERENCE = ["fc-primary", "fc-whole_uniform", "fc-lookup"]  # tie-break: simpler mechanism first
C_SEEDS = tuple(range(6001, 6011))      # 10 sets per scenario; disjoint from V2-C's 5001..5010
FROZEN = "frozen_v3.json"


def eligible(dev_run):
    """fixedcap arms (default configuration, not the -tf variants) whose v3fc-equiv result has no top-1
    disagreement outside near ties and mean KL at most 2x the batch-composition noise floor plus 1e-4."""
    f = Path(dev_run) / "blocks" / "v3fc-equiv.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())["result"]["agreement"]
    floor = d.get("v1-primary-batch1", {}).get("kl_mean", 0.0)
    return {_arm_key(k) for k, v in d.items() if _arm_key(k) in PREFERENCE
            and v.get("top1_disagree_nontie", 1) == 0 and v.get("kl_mean", 1.0) <= 2 * floor + 1e-4}


def dev_ratios(dev_run):
    """{arm: [(scenario, elapsed(arm) / elapsed(v1-primary))]} over fixed-work v3fc-set blocks."""
    out = {}
    for f in sorted(Path(dev_run, "blocks").glob("v3fc-set-*.json")):
        if f.name.count(".") > 1:
            continue
        d = json.loads(f.read_text())
        if d.get("status") != "ok" or d["block"].get("rate"):
            continue
        A = {_arm_key(k): v for k, v in d["result"]["arms"].items()}
        base = A.get(BASELINE, {}).get("elapsed_s")
        if not base:
            continue
        for k, v in A.items():
            if k in PREFERENCE and v.get("elapsed_s"):
                out.setdefault(k, []).append((d["block"]["scenario"], v["elapsed_s"] / base))
    return out


def _gm(x):
    return float(np.exp(np.mean(np.log(np.asarray(x, float)))))


def select(ratios, ok=None):
    """Among eligible arms whose worst per-scenario geometric mean is at most MAX_WORST, the lowest overall
    geometric mean; ties within TIE go to the earlier PREFERENCE entry. If none meets the bound, the best
    geometric mean is still frozen and recorded with met_worst_bound false."""
    rows = []
    for k, r in ratios.items():
        if ok is not None and k not in ok:
            continue
        by = {}
        for sc, x in r:
            by.setdefault(sc, []).append(x)
        rows.append(dict(arm=k, geomean=_gm([x for _, x in r]), worst=max(_gm(v) for v in by.values()), n=len(r),
                         per_scenario={s: _gm(v) for s, v in sorted(by.items())}))
    cand = [x for x in rows if x["worst"] <= MAX_WORST] or rows
    if not cand:
        return None, rows
    best = min(x["geomean"] for x in cand)
    tied = [x for x in cand if x["geomean"] <= best + TIE]
    rank = {a: i for i, a in enumerate(PREFERENCE)}
    pick = dict(min(tied, key=lambda x: (rank.get(x["arm"], 99), x["geomean"])))
    pick["met_worst_bound"] = pick["worst"] <= MAX_WORST
    return pick, rows


def freeze(dev_run, out):
    ok = eligible(dev_run)
    pick, rows = select(dev_ratios(dev_run), ok)
    if pick is None:
        raise SystemExit("no eligible fixedcap arm with development results")
    by = {_arm_key(a["name"]): a for a in fc_arms(16)}
    cand = dict(json.loads(json.dumps(by[pick["arm"]])), name="C-candidate")
    fz = dict(rule=dict(baseline=BASELINE, secondary=SECONDARY, max_worst=MAX_WORST, tie=TIE, preference=PREFERENCE,
                        eligibility="v3fc-equiv: top1_disagree_nontie == 0 and kl_mean <= 2 * noise floor + 1e-4"),
              selection=pick, table=rows, eligible=sorted(ok) if ok is not None else None,
              arms=dict(candidate=cand, baseline=dict(by[BASELINE], name="C-v1-primary"),
                        secondary=dict(by[SECONDARY], name="C-v2-primary-auto")),
              dev_run=str(dev_run))
    Path(out).write_text(json.dumps(fz, indent=1, sort_keys=True))
    return fz


def c_plan(fz, frozen_sha):
    A = fz["arms"]
    arm_list = [A["baseline"], A["secondary"], A["candidate"]]
    tag = dict(frozen_sha256=frozen_sha, frozen_file=FROZEN)
    blocks = [dict(id="v3c-calib", type="v2_calib", split="v2c-calib", n=128, est_s=420, critical=True, **tag),
              dict(id="v3c-equiv", type="v2_equivalence", split="v2c-eval", seed=27, n_seqs=8, seq_len=256, gen_len=48,
                   arms=[A["candidate"]], est_s=300, critical=True, **tag)]
    for sc in ("natural", "skew-moderate"):
        for s in C_SEEDS:
            blocks.append(dict(id=f"v3c-{sc}-{s}", type="v2_set", scenario=sc, split="v2c-eval", seed=s, n=256, rate=None,
                               arms=arm_list, stage="V3-C", sealed=True, est_s=150 * 3 + 60, **tag))
    for s in C_SEEDS[:5]:
        blocks.append(dict(id=f"v3c-natural-cap80-{s}", type="v2_set", scenario="natural", split="v2c-eval", seed=s, n=256,
                           rate="cap80", arms=arm_list, stage="V3-C-load", sealed=True, est_s=200 * 3 + 60, **tag))
    return blocks


def finalize(draft, fresh_dir, c_run, plans_dir, minutes=55):
    fz = json.loads(Path(draft).read_text())
    man = Path(fresh_dir) / "manifest.json"
    fz["fresh_manifest_sha256"] = hashlib.sha256(man.read_bytes()).hexdigest()
    fz["fresh_manifest"] = json.loads(man.read_text())
    c_run = Path(c_run)
    c_run.mkdir(parents=True, exist_ok=True)
    f = c_run / FROZEN
    if f.exists():
        raise SystemExit(f"{f} exists; a freeze is final")
    f.write_text(json.dumps(fz, indent=1, sort_keys=True))
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    out = Path(plans_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, sh in enumerate(shard(c_plan(fz, sha), minutes)):
        fn = f"qwen-v3-C-{i + 1}.json"
        plan = dict(model=QWEN, world=8, extra=16, max_batch=16, margin_s=300, est_factor=1.5, wave="V3-C", blocks=sh)
        (out / fn).write_text(json.dumps(plan, indent=1))
        jobs.append(dict(plan=fn, blocks=[b["id"] for b in sh], est_min=round(sum(b["est_s"] for b in sh) / 60, 1),
                         after=["C-1"] if i else []))
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    return sha, jobs


# ------------------------------------------------------------------------------------------ analysis
def analyze(c_run):
    """Primary: natural, fixed work, 10 sets: geometric mean of elapsed(candidate) / elapsed(v1-primary) with a
    95 percent percentile bootstrap over sets (plans_v2c._boot_ci: 10000 resamples, seed 20270104). The numerical
    gate (v3c-equiv) is reported first; without it no speed claim is made."""
    c_run = Path(c_run)
    fz_sha = hashlib.sha256((c_run / FROZEN).read_bytes()).hexdigest()
    res = dict(frozen_sha256=fz_sha, comparisons={})
    eq = c_run / "blocks" / "v3c-equiv.json"
    if eq.exists():
        d = json.loads(eq.read_text())
        ag = d.get("result", {}).get("agreement", {}) if d.get("block", {}).get("frozen_sha256") == fz_sha else {}
        floor = ag.get("v1-primary-batch1", {}).get("kl_mean")
        c = ag.get("C-candidate")
        res["equivalence"] = ("pending" if c is None or floor is None else
                              "pass" if c.get("top1_disagree_nontie", 1) == 0 and c.get("kl_mean", 1.0) <= 2 * floor + 1e-4
                              else "fail")
    else:
        res["equivalence"] = "pending"

    def ratios(prefix, num, den, key="elapsed_s", sub=None):
        r = []
        for f in sorted((c_run / "blocks").glob(f"{prefix}*.json")):
            if f.name.count(".") > 1:
                continue
            d = json.loads(f.read_text())
            if d.get("status") != "ok" or d["block"].get("frozen_sha256") != fz_sha:
                continue
            A = d["result"]["arms"]
            a, b = A.get(num, {}), A.get(den, {})
            va, vb = (a.get(key), b.get(key)) if sub is None else ((a.get(key) or {}).get(sub), (b.get(key) or {}).get(sub))
            if va and vb:
                r.append(va / vb)
        return r

    spec = {
        "PRIMARY natural fixed-work: candidate / v1-primary": ("v3c-natural-60", "C-candidate", "C-v1-primary", "elapsed_s", None),
        "natural fixed-work: candidate / v2-primary-auto": ("v3c-natural-60", "C-candidate", "C-v2-primary-auto", "elapsed_s", None),
        "skew-moderate fixed-work: candidate / v1-primary": ("v3c-skew-moderate-", "C-candidate", "C-v1-primary", "elapsed_s", None),
        "natural cap80 TPOT p50: candidate / v1-primary": ("v3c-natural-cap80-", "C-candidate", "C-v1-primary", "tpot", "p50"),
        "natural cap80 TTFT p50: candidate / v1-primary": ("v3c-natural-cap80-", "C-candidate", "C-v1-primary", "ttft", "p50"),
    }
    for name, (pre, a, b, key, sub) in spec.items():
        r = ratios(pre, a, b, key, sub)
        if len(r) >= 2:
            gm, ci = _boot_ci(r)
            res["comparisons"][name] = dict(n_sets=len(r), geomean_ratio=gm, ci95=ci, verdict=verdict(ci))
        else:
            res["comparisons"][name] = dict(n_sets=len(r), verdict="pending")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--dev-run", required=True)
    f.add_argument("--out", required=True)
    z = sub.add_parser("finalize")
    z.add_argument("--draft", required=True)
    z.add_argument("--fresh", required=True)
    z.add_argument("--c-run", required=True)
    z.add_argument("--plans", required=True)
    an = sub.add_parser("analyze")
    an.add_argument("--c-run", required=True)
    a = ap.parse_args()
    if a.cmd == "freeze":
        print(json.dumps(freeze(a.dev_run, a.out)["selection"], indent=1))
    elif a.cmd == "finalize":
        sha, jobs = finalize(a.draft, a.fresh, a.c_run, a.plans)
        print(json.dumps(dict(frozen_sha256=sha, jobs=jobs), indent=1))
    else:
        print(json.dumps(analyze(a.c_run), indent=1))


if __name__ == "__main__":
    main()
