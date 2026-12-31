"""V2 runner plans (same block format as expertflow/plans.py; executed by expertflow/runner.py).

Development data only: workloads come from the calibration (counts, capacity) and development
(everything else) splits; the sealed V1 test split is never used.

Wave A  A0 (no model): GPU kernel selftest, topology, microbench. A1 (model): calibration counts,
         V2 numerical equivalence, decode-heavy profile + cost-model fit. A2 (model, after A1):
         prefill-heavy profile, kernel/sync counts.
Wave B  timed matched comparisons, staged: B-screen (one seed per scenario, budget 16, all arms),
         B-sweep (batch size, prompt/output length, budgets 0..64, open-loop rates on a reduced arm
         set), then B-expand (more seeds only where screening shows an effect; generated from results).

    python -m expertflow.v2.plans_v2 write --out-dir plans/v2      # writes JSON plans + shard list
    python -m expertflow.v2.plans_v2 expand --run-dir RUN --out plans/v2/qwen-v2-B-expand.json

Time estimates (est_s) are priors per block (H100/H200 class, 8 GPUs); the runner multiplies them
by est_factor before starting a block and stops cleanly when the allocation would end first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..plans import QWEN

PER_ARM_S = 75  # prior: one arm of a 128-request set incl. warm-up, ~16 requests per rank
RELOAD_S = 240  # prior: budget change reloads the model (slot count changes)


def v1(name, policy, budget=16, **kw):
    return dict(name=name, placement="prefix", extra=budget, policy=policy, **kw)


def v2(name, budget=16, **cfg):
    return dict(name=name, placement="prefix", extra=budget, policy="v2", v2=cfg)


def arms(budget=16, which="all"):
    a = {
        "v1-hash": v1(f"B{budget}-v1-hash", "hash", budget),
        "v1-primary": v1(f"B{budget}-v1-primary", "primary", budget),
        "v1-waterfill-global": v1(f"B{budget}-v1-waterfill-global", "waterfill", budget, info="global", rounds=8),
        "v1-waterfill-stale": v1(f"B{budget}-v1-waterfill-stale", "waterfill", budget, info="stale", rounds=8),
        "v2-primary": v2(f"B{budget}-v2-primary", budget, mode="primary"),
        "v2-primary-auto": v2(f"B{budget}-v2-primary-auto", budget, mode="primary", compute="auto"),
        "v2-waterfill-global": v2(f"B{budget}-v2-waterfill-global", budget, mode="waterfill", info="global"),
        "v2-waterfill-local": v2(f"B{budget}-v2-waterfill-local", budget, mode="waterfill", info="local"),
        "v2-remap-prev": v2(f"B{budget}-v2-remap-prev", budget, mode="remap", info="prev", cost="calib"),
        "v2-remap-ema": v2(f"B{budget}-v2-remap-ema", budget, mode="remap", info="ema", alpha=0.3, refresh=4, cost="calib"),
        "v2-remap_local": v2(f"B{budget}-v2-remap_local", budget, mode="remap_local", info="ema", alpha=0.3, refresh=4, cost="calib"),
        "v2-split-ema": v2(f"B{budget}-v2-split-ema", budget, mode="split", info="ema", alpha=0.3, refresh=4, cost="calib"),
        "v2-adaptive": v2(f"B{budget}-v2-adaptive", budget, mode="adaptive", info="ema", alpha=0.3, refresh=4, cost="calib",
                          fallback="remap"),
        "v2-adaptive-auto": v2(f"B{budget}-v2-adaptive-auto", budget, mode="adaptive", info="ema", alpha=0.3, refresh=4,
                               cost="calib", fallback="remap", compute="auto"),
    }
    sets = {
        "all": list(a),
        "screen": ["v1-hash", "v1-primary", "v1-waterfill-global", "v2-primary", "v2-primary-auto", "v2-waterfill-global",
                   "v2-remap-ema", "v2-remap_local", "v2-split-ema", "v2-adaptive", "v2-adaptive-auto"],
        "sweep": ["v1-hash", "v1-primary", "v2-primary", "v2-primary-auto", "v2-waterfill-global", "v2-remap-ema", "v2-adaptive-auto"],
        "budget": ["v1-hash", "v1-primary", "v2-primary", "v2-waterfill-global", "v2-remap-ema", "v2-adaptive-auto"],
        "equiv": ["v2-primary", "v2-primary-auto", "v2-waterfill-global", "v2-waterfill-local", "v2-remap-prev", "v2-remap_local",
                  "v2-split-ema", "v2-adaptive", "v2-adaptive-auto"],
        "profile": ["v1-hash", "v1-primary", "v1-waterfill-global", "v1-waterfill-stale", "v2-primary", "v2-primary-auto",
                    "v2-waterfill-global", "v2-waterfill-local", "v2-remap-ema", "v2-remap_local", "v2-split-ema", "v2-adaptive"],
        "kernels": ["v1-hash", "v1-primary", "v1-waterfill-global", "v2-primary", "v2-primary-auto", "v2-waterfill-global",
                    "v2-remap-ema", "v2-adaptive"],
    }
    return [a[k] for k in sets[which]]


PROFILE_ARMS = arms(16, "profile")


def _set(bid, scenario, seed, arm_list, n=128, rate=None, est_per_arm=PER_ARM_S, **kw):
    return dict(id=bid, type="v2_set", scenario=scenario, split="development", seed=seed, n=n, rate=rate, arms=arm_list,
                est_s=est_per_arm * len(arm_list) + 60, **kw)


def wave_a():
    blocks = [
        dict(id="v2a-calib", type="v2_calib", n=128, est_s=420, critical=True),
        dict(id="v2a-equiv", type="v2_equivalence", n_seqs=8, seq_len=256, gen_len=48, arms=arms(16, "equiv"), est_s=600, critical=True),
        dict(id="v2a-profile-decode", type="v2_profile", scenario="natural", split="development", seed=101, n=128, out_len=[48, 96],
             max_batch=16, arms=PROFILE_ARMS, fit_from=["B16-v1-primary", "B16-v1-hash", "B16-v2-primary"],
             gather_arm="B16-v2-waterfill-global", decide_arm="B16-v2-waterfill-global", est_s=60 * len(PROFILE_ARMS) + 60),
        dict(id="v2a-profile-prefill", type="v2_profile", scenario="skew-moderate", split="development", seed=102, n=128,
             out_len=[4, 8], max_batch=32, max_prompt_tokens=1024, arms=PROFILE_ARMS, est_s=40 * len(PROFILE_ARMS) + 60),
        dict(id="v2a-kernels", type="v2_kernels", scenario="natural", split="development", seed=103, n=16, out_len=[8, 8],
             arms=arms(16, "kernels"), est_s=480),
    ]
    # A1: calibration, equivalence, decode profile + cost fit; A2 (after A1): prefill profile, kernel counts
    return plan_of(blocks[:3], "V2-A1"), plan_of(blocks[3:], "V2-A2")


SCREEN = [("uniform", None), ("natural", None), ("skew-mild", None), ("skew-moderate", None), ("skew-severe", None),
          ("burst", "cap80"), ("shift", "cap80"), ("drift", None), ("rank-split", None), ("rank-hot", None)]


def wave_b_screen(seed=11):
    a = arms(16, "screen")
    return [_set(f"v2b-screen-{sc}-{seed}", sc, seed, a, rate=rate, stage="screen", budget=16) for sc, rate in SCREEN]


def wave_b_sweep(seed=21):
    a = arms(16, "sweep")
    bl = []
    for sc in ("natural", "skew-severe"):
        for mb in (4, 64):  # 16 is the screening default
            bl.append(_set(f"v2b-batch{mb}-{sc}-{seed}", sc, seed, a, n=max(128, 8 * mb), max_batch=mb, stage="batch", budget=16,
                           est_per_arm=PER_ARM_S * (2 if mb == 64 else 1)))
        bl.append(_set(f"v2b-prefill-{sc}-{seed}", sc, seed, a, out_len=[4, 8], max_prompt_tokens=1024, max_batch=32,
                       stage="length", budget=16, est_per_arm=45))
        bl.append(_set(f"v2b-shortprompt-{sc}-{seed}", sc, seed, a, out_len=[128, 256], max_prompt_tokens=128, stage="length",
                       budget=16, est_per_arm=PER_ARM_S * 2))
    for rate in ("cap50", "cap100"):
        bl.append(_set(f"v2b-rate-{rate}-natural-{seed}", "natural", seed, a, rate=rate, stage="rate", budget=16))
    return bl


def wave_b_budget(seed=31):
    bl = []
    for budget in (0, 8, 32, 64):
        a = arms(budget, "budget")
        for sc in ("natural", "skew-severe"):
            bl.append(_set(f"v2b-budget{budget}-{sc}-{seed}", sc, seed, a, stage="budget", budget=budget,
                           est_per_arm=PER_ARM_S))
        bl[-2]["est_s"] += RELOAD_S
    return bl


def shard(blocks, minutes=45, staging_min=10):
    """Greedy shards of consecutive blocks with sum(est_s) * 1.5 + staging <= minutes."""
    out, cur, t = [], [], 0.0
    for b in blocks:
        need = b["est_s"] * 1.5 / 60
        if cur and t + need + staging_min > minutes:
            out.append(cur)
            cur, t = [], 0.0
        cur.append(b)
        t += need
    if cur:
        out.append(cur)
    return out


def plan_of(blocks, wave):
    return dict(model=QWEN, world=8, extra=16, max_batch=16, margin_s=300, est_factor=1.5, wave=wave, blocks=blocks)


def write_all(out_dir, minutes=55):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, pa, after in zip(("A1", "A2"), wave_a(), (["A0"], ["A1"])):
        fn = f"qwen-v2-{name}.json"
        (out / fn).write_text(json.dumps(pa, indent=1))
        jobs.append(dict(plan=fn, blocks=[b["id"] for b in pa["blocks"]], est_min=_mins(pa["blocks"]), after=after))
    for name, bl in (("B-screen", wave_b_screen()), ("B-sweep", wave_b_sweep()), ("B-budget", wave_b_budget())):
        for i, sh in enumerate(shard(bl, minutes)):
            fn = f"qwen-v2-{name}-{i + 1}.json"
            (out / fn).write_text(json.dumps(plan_of(sh, "V2-" + name), indent=1))
            jobs.append(dict(plan=fn, blocks=[b["id"] for b in sh], est_min=_mins(sh), after=["A1"]))
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    return jobs


def _mins(blocks):
    return round(sum(b["est_s"] for b in blocks) / 60, 1)


def expand(run_dir, threshold=0.03, seeds=(12, 13)):
    """B-expand: repeat screening scenarios with more seeds where any V2 arm's fixed-work time differs
    from v1-primary by more than ``threshold`` (either direction). Reads screen blocks only."""
    run = Path(run_dir)
    picked = []
    for sc, rate in SCREEN:
        f = run / "blocks" / f"v2b-screen-{sc}-11.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if d.get("status") != "ok":
            continue
        A = d["result"]["arms"]
        base = A.get("B16-v1-primary", {}).get("elapsed_s")
        if not base:
            continue
        eff = max(abs(v["elapsed_s"] / base - 1) for k, v in A.items() if "-v2-" in k and v.get("elapsed_s"))
        if eff > threshold:
            picked.append((sc, rate, eff))
    blocks = [_set(f"v2b-expand-{sc}-{s}", sc, s, arms(16, "screen"), rate=rate, stage="expand", budget=16)
              for sc, rate, _ in picked for s in seeds]
    return plan_of(blocks, "V2-B-expand"), picked


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--out-dir", default="plans/v2")
    w.add_argument("--minutes", type=float, default=55)
    e = sub.add_parser("expand")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "write":
        print(json.dumps(write_all(a.out_dir, a.minutes), indent=1))
    else:
        plan, picked = expand(a.run_dir)
        Path(a.out).write_text(json.dumps(plan, indent=1))
        print(json.dumps(dict(picked=picked, blocks=len(plan["blocks"])), indent=1))


if __name__ == "__main__":
    main()
