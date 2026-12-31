"""Experiment plans. Block order is priority order: if the allocation ends, the most important
evidence exists first and resume continues from the first unfinished block.

Estimates (est_s) are conservative priors replaced by measured values after the pilot; they are
excluded from block hashes so updating them never invalidates completed blocks.
"""
from __future__ import annotations

QWEN = dict(repo="Qwen/Qwen3-30B-A3B-Instruct-2507", revision="0d7cf23991f4", experts=128, top_k=8)
MIXTRAL = dict(repo="mistralai/Mixtral-8x7B-Instruct-v0.1", revision="602298b38fe3", experts=8, top_k=2)

DISPATCH_ARMS = [
    ("hash", dict(policy="hash")),
    ("primary", dict(policy="primary")),
    ("round_robin", dict(policy="round_robin")),
    ("local", dict(policy="local")),
    ("waterfill-global", dict(policy="waterfill", info="global", rounds=8)),
    ("waterfill-local", dict(policy="waterfill", info="local", rounds=8)),
    ("waterfill-stale", dict(policy="waterfill", info="stale", rounds=8)),
    ("greedy", dict(policy="greedy")),
]


def _arm(name, **kw):
    return dict(name=name, **kw)


def set_block(bid, scenario, split, seed, arms, n=256, rate=None, est_per_arm=150, **kw):
    return dict(id=bid, type="set", scenario=scenario, split=split, seed=seed, n=n, rate=rate, arms=arms,
                est_s=est_per_arm * len(arms) + 60, **kw)


def qwen_plan(world=8, seeds_dev=(1, 2, 3), seeds_test=tuple(range(1, 11)), n=256, quick=False):
    blocks = []
    blocks.append(dict(id="w1-equivalence", type="equivalence", n_seqs=8, seq_len=256, extra=16, est_s=1500, critical=True))
    blocks.append(dict(id="w2-calibrate", type="calibrate", scenarios=["fixed", "shift"], n=n, n_trace=128, est_s=2400, critical=True))
    blocks.append(dict(id="w2-calib-load", type="calib_load", n=n, rate="cap50", est_s=600))
    blocks.append(dict(id="w2-demo", type="demo", out_len=40, est_s=600,
                       arms=[_arm("demo-baseline", placement="prefix", extra=16, policy="hash"),
                             _arm("demo-replica", placement="prefix", extra=16, policy="waterfill", info="global", rounds=8)]))
    # Stage D: dispatch only, fixed prefix-fit placement, per budget (slot count fixed within a budget)
    for budget in (16, 32):
        for sc, rate in (("fixed", None), ("stable", "cap80"), ("shift", "cap80")):
            for seed in seeds_dev:
                arms = [_arm(f"D{budget}-{nm}", placement="prefix", extra=budget, **cfg) for nm, cfg in DISPATCH_ARMS
                        if not (nm == "greedy" and sc != "fixed")]
                blocks.append(set_block(f"w3-D-{budget}-{sc}-{seed}", sc, "development", seed, arms, n=n, rate=rate, budget=budget, stage="D"))
    # zero extra slots: all dispatchers must agree (fast path); one check per scenario
    for seed in seeds_dev[:2]:
        arms = [_arm("D0-hash", placement="uniform", extra=0, policy="hash"), _arm("D0-waterfill-global", placement="uniform", extra=0, policy="waterfill")]
        blocks.append(set_block(f"w3-Z-0-fixed-{seed}", "fixed", "development", seed, arms, n=n, stage="Z", budget=0))
    # bounded-iteration pilot for the approximation (4/8/16 rounds), fixed work only
    for seed in seeds_dev:
        arms = [_arm(f"R-{r}", placement="prefix", extra=16, policy="waterfill", info="global", rounds=r) for r in (4, 8, 16)]
        blocks.append(set_block(f"w3-R-16-fixed-{seed}", "fixed", "development", seed, arms, n=n, stage="R"))
    blocks.append(dict(id="w3-selectD", type="select_d", est_s=30))
    # Stage M: placement under the winning dispatcher ('@D'), same memory budget for every arm
    ctl = lambda preset, mode="active", H="auto": dict(preset=preset, mode=mode, H=H)
    M_arms = [
        _arm("M-uniform", placement="uniform", extra="@D", policy="@D"),
        _arm("M-prefix", placement="prefix", extra="@D", policy="@D"),
        _arm("M-eplb", placement="eplb", extra="@D", policy="@D"),
        _arm("M-peak", placement="peak", extra="@D", policy="@D"),
        _arm("M-ctl-conservative", placement="prefix", extra="@D", policy="@D", controller=ctl("conservative")),
        _arm("M-ctl-speed", placement="prefix", extra="@D", policy="@D", controller=ctl("speed")),
        _arm("M-ctl-smoothed", placement="prefix", extra="@D", policy="@D", controller=ctl("smoothed")),
        _arm("M-ctl-conservative-shadow", placement="prefix", extra="@D", policy="@D", controller=ctl("conservative", "shadow")),
    ]
    for sc, rate in (("fixed", None), ("shift", "cap80"), ("burst", "cap80"), ("reversal", "cap80"), ("stable", "cap80")):
        for seed in seeds_dev:
            blocks.append(set_block(f"w3-M-{sc}-{seed}", sc, "development", seed, M_arms, n=n, rate=rate, stage="M"))
    # small sensitivity subset: interval half/double, guard 3%, no guard, no copy charge in planning
    A_arms = [_arm("A-conservative", placement="prefix", extra="@D", policy="@D", controller=ctl("conservative")),
              _arm("A-Hhalf", placement="prefix", extra="@D", policy="@D", controller=ctl("conservative", H="half")),
              _arm("A-Hdouble", placement="prefix", extra="@D", policy="@D", controller=ctl("conservative", H="double")),
              _arm("A-guard3", placement="prefix", extra="@D", policy="@D", controller=ctl("guard3")),
              _arm("A-noguard", placement="prefix", extra="@D", policy="@D", controller=ctl("noguard")),
              _arm("A-nocharge", placement="prefix", extra="@D", policy="@D", controller=ctl("nocharge"))]
    for seed in seeds_dev[:2]:
        blocks.append(set_block(f"w3-A-shift-{seed}", "shift", "development", seed, A_arms, n=n, rate="cap80", stage="A"))
    # Stage J: 2x2 static/adaptive placement x baseline/selected dispatch
    J_arms = [_arm("J-static-hash", placement="prefix", extra="@D", policy="hash"),
              _arm("J-static-sel", placement="prefix", extra="@D", policy="@D"),
              _arm("J-adapt-hash", placement="prefix", extra="@D", policy="hash", controller=ctl("conservative")),
              _arm("J-adapt-sel", placement="prefix", extra="@D", policy="@D", controller=ctl("conservative"))]
    for sc, rate in (("fixed", None), ("shift", "cap80")):
        for seed in seeds_dev:
            blocks.append(set_block(f"w3-J-{sc}-{seed}", sc, "development", seed, J_arms, n=n, rate=rate, stage="J"))
    blocks.append(dict(id="w3-quality-dev", type="quality", split="development",
                       tasks=dict(mmlu=400, hellaswag=400, gsm8k=96, wikitext2=48),
                       arms=[_arm("q-base", placement="prefix", extra="@D", policy="hash"), _arm("q-sel", placement="prefix", extra="@D", policy="@D")],
                       est_s=1500))
    blocks.append(dict(id="w4-freeze", type="freeze", est_s=60, critical=True))
    # Wave 5 sealed: balanced classes, 10 independent sets each, randomized order inside each set
    for sc, rate in (("fixed", None), ("stable", "cap80"), ("shift", "cap80")):
        for seed in seeds_test:
            blocks.append(set_block(f"w5-P-{sc}-{seed}", sc, "test", 1000 + seed, ["frozen:baseline", "frozen:candidate"],
                                    n=n, rate=rate, stage="P", sealed=True))
    # one block per task: the full final splits do not fit one 2-hour job (QOS cap of 960 GPU-minutes per job)
    for task, est in (("mmlu", 2400), ("hellaswag", 2400), ("gsm8k", 1800), ("wikitext2", 600)):
        blocks.append(dict(id=f"w5-quality-final-{task}", type="quality", split="final", tasks={task: None},
                           arms=["frozen:baseline", "frozen:candidate"], est_s=est))
    for load in ("cap25", "cap50", "cap100", "cap125"):
        blocks.append(set_block(f"w5-L-stable-{load}", "stable", "test", 2000, ["frozen:baseline", "frozen:candidate"], n=n, rate=load,
                                stage="L", sealed=True))
    plan = dict(model=QWEN, world=world, extra=16, max_batch=16, margin_s=900, est_factor=1.5, blocks=blocks)
    if quick:
        plan["blocks"] = [b for b in blocks if b["id"] in ("w1-equivalence", "w2-calibrate")]
    return plan


def mixtral_plan(world=4, seeds=(1, 2, 3, 4, 5), n=128):
    """Cross-architecture check: baseline, selected dispatch, selected joint policy, no-replica control.
    8 experts on 4 ranks: the smallest equal-slot replica budget is 4 slots (50%); 12.5% and 25% are infeasible."""
    blocks = [dict(id="x1-equivalence", type="equivalence", n_seqs=4, seq_len=256, extra=4, est_s=1800, stock_reference=False,
                   policies=["primary", "hash", "round_robin", "waterfill", "greedy"], critical=True),
              dict(id="x2-calibrate", type="calibrate", scenarios=["fixed", "shift"], n=n, n_trace=64, est_s=2400, critical=True),
              dict(id="x2-calib-load", type="calib_load", n=n, rate="cap50", est_s=600)]
    arms = [_arm("X-noreplica", placement="uniform", extra=0, policy="primary"),
            _arm("X-baseline", placement="prefix", extra=4, policy="hash"),
            _arm("X-dispatch", placement="prefix", extra=4, policy="waterfill", info="global", rounds=8),
            _arm("X-joint", placement="prefix", extra=4, policy="waterfill", info="global", rounds=8,
                 controller=dict(preset="conservative", mode="active", H="auto"))]
    for sc, rate in (("fixed", None), ("shift", "cap80")):
        for seed in seeds:
            # the no-replica arm changes the slot count; the runner reloads (untimed) to keep it matched in-set
            blocks.append(set_block(f"x3-S-{sc}-{seed}", sc, "test", 3000 + seed, arms, n=n, rate=rate, stage="X", est_per_arm=240))
    return dict(model=MIXTRAL, world=world, extra=4, max_batch=16, margin_s=900, est_factor=1.5, blocks=blocks)
