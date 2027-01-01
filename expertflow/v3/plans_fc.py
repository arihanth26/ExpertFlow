"""Runner plans for the opt-in fixed-capacity execution path (expertflow/fixedcap.py).

Same block format as expertflow/v2/plans_v2.py, executed by expertflow/runner.py through
slurm/run.sbatch. Development data only (calibration split for counts and capacity, development split
for everything else); the sealed V1 test split is never used. Seeds 41 to 43 are not used by any V2
plan.

Arms (budget 16, prefix-fit placement, identical for every arm):
  v1-primary            existing EP path, primary replica (reference)
  v2-primary-auto       V2 fused pipeline with batched expert compute (best V2 execution path)
  fc-primary            fixedcap, primary replica
  fc-lookup             fixedcap, local-first lookup table (expertflow/replica_lookup.py)
  fc-whole_uniform      fixedcap, one fixed copy per expert (expertflow/whole_expert.py, uniform prior)
  fc-lookup-graph       optional (--graph): fc-lookup with per-layer CUDA graph replay, power-of-two capacity

Blocks
  v3fc-calib      routing counts + capacity for this run directory (prefix placement, capN rates)
  v3fc-equiv      teacher-forced logits and greedy generation vs v1-primary with the batch-composition
                  noise floor; the "-tf" arms raise max_tokens so the 8 x 64 teacher-forced rows also go
                  through fixedcap (the default arms serve decode with fixedcap and prefill with the
                  existing path)
  v3fc-profile    decode phase profile (EF_PROFILE-style detail timers, explicit sync counts)
  v3fc-set-*      matched timed comparisons: natural, skew-moderate, burst (open loop at 80 % capacity),
                  rank-hot; three seeds each; arm order randomized per block by the runner

    python -m expertflow.v3.plans_fc write --out-dir plans/v3fc

est_s values are priors (8 GPUs, H100/H200 class or 8 Blackwell MIG slices); the runner multiplies
them by est_factor and refuses to start a block that would not finish inside the allocation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..plans import QWEN

PER_ARM_S = 75
SCENARIOS = [("natural", None), ("skew-moderate", None), ("burst", "cap80"), ("rank-hot", None)]
SEEDS = (41, 42, 43)


def _base(name, budget, policy, **kw):
    return dict(name=f"B{budget}-{name}", placement="prefix", extra=budget, policy=policy, **kw)


def arms(budget=16, tf=False, compute="dense", graph=False):
    fc = dict(max_tokens=512) if tf else {}
    if compute != "dense":
        fc["compute"] = compute
    sfx = "-tf" if tf else ""
    extra = [_base("fc-lookup-graph" + sfx, budget, "lookup", exec="fixedcap", fixedcap=dict(fc, graph=True, round="pow2"))] if graph else []
    return extra + [
        _base("v1-primary", budget, "primary"),
        _base("v2-primary-auto", budget, "v2", v2=dict(mode="primary", compute="auto")),
        _base("fc-primary" + sfx, budget, "primary", exec="fixedcap", fixedcap=dict(fc)),
        _base("fc-lookup" + sfx, budget, "lookup", exec="fixedcap", fixedcap=dict(fc)),
        _base("fc-whole_uniform" + sfx, budget, "whole_uniform", exec="fixedcap", fixedcap=dict(fc)),
    ]


def blocks(budget=16, compute="dense", graph=False):
    a = arms(budget, compute=compute, graph=graph)
    eq_arms = [x for x in a if x["name"] != f"B{budget}-v1-primary"] + [x for x in arms(budget, True, compute, graph) if "fc-" in x["name"]]
    out = [
        dict(id="v3fc-calib", type="v2_calib", n=128, est_s=420, critical=True),
        dict(id="v3fc-equiv", type="v2_equivalence", n_seqs=8, seq_len=64, gen_len=48, arms=eq_arms,
             est_s=90 * len(eq_arms) + 120, critical=True),
        dict(id="v3fc-profile", type="v2_profile", scenario="natural", split="development", seed=141, n=128, out_len=[48, 96],
             max_batch=16, arms=a, est_s=60 * len(a) + 60),
    ]
    for seed in SEEDS:
        for sc, rate in SCENARIOS:
            out.append(dict(id=f"v3fc-set-{sc}-{seed}", type="v2_set", scenario=sc, split="development", seed=seed, n=128,
                            rate=rate, arms=a, stage="v3fc", budget=budget, est_s=PER_ARM_S * len(a) + 60))
    return out


def plan_of(bl, wave):
    return dict(model=QWEN, world=8, extra=16, max_batch=16, margin_s=300, est_factor=1.5, wave=wave, blocks=bl)


def shard(bl, minutes=55, staging_min=10):
    out, cur, t = [], [], 0.0
    for b in bl:
        need = b["est_s"] * 1.5 / 60
        if cur and t + need + staging_min > minutes:
            out.append(cur)
            cur, t = [], 0.0
        cur.append(b)
        t += need
    if cur:
        out.append(cur)
    return out


def write_all(out_dir, minutes=55, compute="dense", graph=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, sh in enumerate(shard(blocks(compute=compute, graph=graph), minutes)):
        fn = f"qwen-v3fc-{i + 1}.json"
        (out / fn).write_text(json.dumps(plan_of(sh, "V3-fixedcap"), indent=1))
        jobs.append(dict(plan=fn, blocks=[b["id"] for b in sh], est_min=round(sum(b["est_s"] for b in sh) / 60, 1),
                         after=[] if i == 0 else ["qwen-v3fc-1.json"]))
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--out-dir", default="plans/v3fc")
    w.add_argument("--minutes", type=float, default=55)
    w.add_argument("--compute", default="dense", choices=["dense", "fold", "grouped"],
                   help="fixedcap expert compute for every fc arm (pick from the GPU smoke microbenchmark)")
    w.add_argument("--graph", action="store_true", help="add arm fc-lookup-graph (per-layer CUDA graph replay, pow2 capacity)")
    a = ap.parse_args()
    print(json.dumps(write_all(a.out_dir, a.minutes, a.compute, a.graph), indent=1))


if __name__ == "__main__":
    main()
