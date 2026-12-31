"""V2-C: pre-registered freeze and held-out evaluation on a fresh prompt pool (see PREREGISTRATION.md).

Order (each step on the login node except the GPU jobs; nothing here runs automatically):
  1. freeze     after V2-B: select the single V2 candidate from development blocks with the rule below,
                resolve its cost parameters to explicit numbers, write <dev run>/frozen_v2.draft.json.
  2. prepare    python -m expertflow.v2.fresh_data ... (held-out pool, built only now).
  3. finalize   add the pool manifest sha256, write <C run>/frozen_v2.json and the C plan whose blocks
                carry the frozen file's sha256 (V2-C blocks refuse to run otherwise).
  4. GPU jobs   the C plan shards (run dir distinct from every V1/V2 development run).
  5. analyze    pre-registered primary and secondary statistics from the C blocks only.

    python -m expertflow.v2.plans_v2c freeze --dev-run RUN_B --out RUN_B/frozen_v2.draft.json
    python -m expertflow.v2.plans_v2c finalize --draft RUN_B/frozen_v2.draft.json --fresh data/v2c --c-run RUN_C --plans plans/v2c
    python -m expertflow.v2.plans_v2c analyze --c-run RUN_C
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..plans import QWEN
from .plans_v2 import shard

# --------------------------------------------------------------------------------------------- rule
BASELINE = "v1-primary"            # primary comparison (fastest V1 dispatcher on V1 development data)
SECONDARY_BASELINE = "v1-hash"     # vLLM-style reference
MAX_WORST = 1.02                   # a candidate may not be more than 2 percent slower on any screened scenario
PREFERENCE = ["v2-primary-auto", "v2-primary", "v2-remap-ema", "v2-remap_local", "v2-split-ema", "v2-waterfill-local",
              "v2-waterfill-global", "v2-adaptive", "v2-adaptive-auto"]  # tie-break: simpler mechanism first
TIE = 0.005                        # geometric means within 0.5 percent count as tied
C_SEEDS = tuple(range(5001, 5011))  # 10 independent sets per scenario
N_BOOT, BOOT_SEED = 10000, 20270104


def _arm_key(name):
    return name.split("-", 1)[1] if name.startswith("B") and "-" in name else name


def eligible(dev_run):
    """Arms whose V2-A equivalence passed: no top-1 disagreement outside near ties and mean KL at most
    2x the batch-composition noise floor (+1e-4)."""
    f = Path(dev_run) / "blocks" / "v2a-equiv.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())["result"]["agreement"]
    floor = d.get("v1-primary-batch1", {}).get("kl_mean", 0.0)
    return {_arm_key(k) for k, v in d.items() if k != "v1-primary-batch1"
            and v.get("top1_disagree_nontie", 1) == 0 and v.get("kl_mean", 1.0) <= 2 * floor + 1e-4}


def screen_ratios(dev_run):
    """{arm: [elapsed(arm) / elapsed(v1-primary)] over fixed-arrival screen/expand blocks at budget 16}."""
    out = {}
    for f in sorted(Path(dev_run, "blocks").glob("v2b-*.json")):
        if not (f.name.startswith("v2b-screen-") or f.name.startswith("v2b-expand-")) or f.name.count(".") > 1:
            continue
        d = json.loads(f.read_text())
        if d.get("status") != "ok" or d["block"].get("rate"):
            continue
        A = {_arm_key(k): v for k, v in d["result"]["arms"].items()}
        base = A.get(BASELINE, {}).get("elapsed_s")
        if not base:
            continue
        for k, v in A.items():
            if k.startswith("v2-") and v.get("elapsed_s"):
                out.setdefault(k, []).append(v["elapsed_s"] / base)
    return out


def select(ratios, ok=None):
    """Pre-registered selection: among eligible arms with worst-case ratio <= MAX_WORST, the lowest
    geometric-mean ratio; ties (within TIE) go to the earlier entry of PREFERENCE."""
    rows = []
    for k, r in ratios.items():
        if ok is not None and k not in ok:
            continue
        r = np.asarray(r, float)
        rows.append(dict(arm=k, geomean=float(np.exp(np.log(r).mean())), worst=float(r.max()), n=len(r)))
    cand = [x for x in rows if x["worst"] <= MAX_WORST]
    if not cand:
        cand = rows  # nothing meets the bound: still freeze the best geomean, recorded as such
    if not cand:
        return None, rows
    best = min(x["geomean"] for x in cand)
    tied = [x for x in cand if x["geomean"] <= best + TIE]
    rank = {a: i for i, a in enumerate(PREFERENCE)}
    pick = min(tied, key=lambda x: (rank.get(x["arm"], 99), x["geomean"]))
    pick["met_worst_bound"] = pick["worst"] <= MAX_WORST
    return pick, rows


def freeze(dev_run, out):
    from .plans_v2 import arms
    ok = eligible(dev_run)
    pick, rows = select(screen_ratios(dev_run), ok)
    if pick is None:
        raise SystemExit("no screened V2 arm results; run V2-B first")
    by = {_arm_key(a["name"]): a for a in arms(16, "all")}
    cand = json.loads(json.dumps(by[pick["arm"]]))
    cost_f = Path(dev_run) / "calib" / "cost_v2.json"
    if cand.get("v2", {}).get("cost") == "calib":
        cand["v2"]["cost"] = json.loads(cost_f.read_text()) if cost_f.exists() else None
        if cand["v2"]["cost"] is None:
            from .core import CostParams
            cand["v2"]["cost"] = CostParams().to_dict()
    cand["name"] = "C-candidate"
    base = dict(by[BASELINE], name="C-v1-primary")
    sec = dict(by[SECONDARY_BASELINE], name="C-v1-hash")
    fz = dict(rule=dict(baseline=BASELINE, max_worst=MAX_WORST, tie=TIE, preference=PREFERENCE,
                        eligibility="v2a-equiv: top1_disagree_nontie == 0 and kl_mean <= 2 * noise floor + 1e-4"),
              selection=pick, table=rows, eligible=sorted(ok) if ok is not None else None,
              arms=dict(candidate=cand, baseline=base, secondary=sec), dev_run=str(dev_run))
    Path(out).write_text(json.dumps(fz, indent=1, sort_keys=True))
    return fz


def c_plan(fz, frozen_sha):
    A = fz["arms"]
    arm_list = [A["baseline"], A["secondary"], A["candidate"]]
    blocks = [dict(id="v2c-calib", type="v2_calib", split="v2c-calib", n=128, frozen_sha256=frozen_sha, est_s=420, critical=True),
              dict(id="v2c-equiv", type="v2_equivalence", split="v2c-eval", n_seqs=8, seq_len=256, gen_len=48,
                   arms=[A["candidate"]], frozen_sha256=frozen_sha, est_s=300, critical=True)]
    for sc in ("natural", "skew-moderate"):
        for s in C_SEEDS:
            blocks.append(dict(id=f"v2c-{sc}-{s}", type="v2_set", scenario=sc, split="v2c-eval", seed=s, n=256, rate=None,
                               arms=arm_list, frozen_sha256=frozen_sha, stage="C", sealed=True, est_s=150 * 3 + 60))
    for s in C_SEEDS[:5]:
        blocks.append(dict(id=f"v2c-natural-cap80-{s}", type="v2_set", scenario="natural", split="v2c-eval", seed=s, n=256,
                           rate="cap80", arms=arm_list, frozen_sha256=frozen_sha, stage="C-load", sealed=True, est_s=200 * 3 + 60))
    return blocks


def finalize(draft, fresh_dir, c_run, plans_dir, minutes=55):
    fz = json.loads(Path(draft).read_text())
    man = Path(fresh_dir) / "manifest.json"
    fz["fresh_manifest_sha256"] = hashlib.sha256(man.read_bytes()).hexdigest()
    fz["fresh_manifest"] = json.loads(man.read_text())
    c_run = Path(c_run)
    c_run.mkdir(parents=True, exist_ok=True)
    f = c_run / "frozen_v2.json"
    if f.exists():
        raise SystemExit(f"{f} exists; a freeze is final")
    f.write_text(json.dumps(fz, indent=1, sort_keys=True))
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    blocks = c_plan(fz, sha)
    out = Path(plans_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, sh in enumerate(shard(blocks, minutes)):
        fn = f"qwen-v2-C-{i + 1}.json"
        plan = dict(model=QWEN, world=8, extra=16, max_batch=16, margin_s=300, est_factor=1.5, wave="V2-C", blocks=sh)
        (out / fn).write_text(json.dumps(plan, indent=1))
        jobs.append(dict(plan=fn, blocks=[b["id"] for b in sh], est_min=round(sum(b["est_s"] for b in sh) / 60, 1),
                         after=["C-1"] if i else []))
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    return sha, jobs


# ------------------------------------------------------------------------------------------ analysis
def _boot_ci(r, n=N_BOOT, seed=BOOT_SEED):
    r = np.log(np.asarray(r, float))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), (n, len(r)))
    m = r[idx].mean(1)
    return float(np.exp(r.mean())), [float(np.exp(np.percentile(m, 2.5))), float(np.exp(np.percentile(m, 97.5)))]


def verdict(ci):
    if ci[1] < 1.0:
        return "faster"
    if ci[0] > 1.0:
        return "slower"
    if ci[1] < 1.02:
        return "not slower (within 2 percent)"
    return "inconclusive"


def analyze(c_run):
    """Primary: natural, fixed arrival, 10 sets: geometric mean of elapsed(candidate) / elapsed(v1-primary),
    95 percent percentile-bootstrap CI over sets. Secondary (Holm-adjusted descriptively): vs v1-hash;
    skew-moderate; open-loop TPOT/TTFT medians. Uses V2-C blocks only."""
    c_run = Path(c_run)
    fz_sha = hashlib.sha256((c_run / "frozen_v2.json").read_bytes()).hexdigest()
    res = dict(frozen_sha256=fz_sha, comparisons={})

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
            va, vb = (a.get(key), b.get(key)) if sub is None else (a.get(key, {}).get(sub), b.get(key, {}).get(sub))
            if va and vb:
                r.append(va / vb)
        return r

    spec = {
        "PRIMARY natural fixed-work: candidate / v1-primary": ("v2c-natural-50", "C-candidate", "C-v1-primary", "elapsed_s", None),
        "natural fixed-work: candidate / v1-hash": ("v2c-natural-50", "C-candidate", "C-v1-hash", "elapsed_s", None),
        "skew-moderate fixed-work: candidate / v1-primary": ("v2c-skew-moderate-", "C-candidate", "C-v1-primary", "elapsed_s", None),
        "natural cap80 TPOT p50: candidate / v1-primary": ("v2c-natural-cap80-", "C-candidate", "C-v1-primary", "tpot", "p50"),
        "natural cap80 TTFT p50: candidate / v1-primary": ("v2c-natural-cap80-", "C-candidate", "C-v1-primary", "ttft", "p50"),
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
    ap = argparse.ArgumentParser()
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
