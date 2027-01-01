"""V2-B development analysis (screen and expand blocks, fixed-work, budget 16). Written before the B-expand
repeats were available; it reads development blocks only and never the V2-C pool.

For every block (one scenario and seed; each arm runs once, in a randomized order) and arm, the ratio
elapsed(arm) / elapsed(v1-primary) is formed. Per arm we report the geometric mean ratio over blocks with a
95 percent percentile bootstrap interval that resamples blocks within each scenario (stratified), the worst
per-scenario geometric mean, and the same summary for ITL p99 and E2E p99. A drift check reports the
Spearman correlation between an arm's position in the run order and its log ratio, pooled over arms.

    python -m expertflow.v2.analyze_b --blocks results/v2/dev/blocks --out results/v2/dev/analysis-b.json
    python -m expertflow.v2.analyze_b --blocks <run>/blocks --prefix v3fc-set- --out analysis-fc.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASE = "v1-primary"
METRICS = {"elapsed": lambda a: a.get("elapsed_s"), "itl_p99": lambda a: (a.get("itl") or {}).get("p99"),
           "e2e_p99": lambda a: (a.get("e2e") or {}).get("p99")}


def _key(name: str) -> str:
    return name.split("-", 1)[1] if name.startswith("B") and "-" in name else name


PREFIXES = ("v2b-screen-", "v2b-expand-")


def load(blocks_dir: Path, prefixes: tuple[str, ...] = PREFIXES) -> list[dict]:
    out = []
    for f in sorted(Path(blocks_dir).glob("*.json")):
        if not f.name.startswith(tuple(prefixes)) or ".failed." in f.name:
            continue
        d = json.loads(f.read_text())
        if d.get("status") != "ok" or d["block"].get("rate"):
            continue
        r = d["result"]
        arms = {_key(k): v for k, v in r["arms"].items()}
        if BASE not in arms:
            continue
        out.append(dict(id=d["block_id"], scenario=d["block"]["scenario"], seed=d["block"].get("seed"),
                        order=[_key(x) for x in r.get("order", [])], arms=arms))
    return out


def _gm(x):
    return float(np.exp(np.mean(np.log(x))))


def summarize(blocks: list[dict], n_boot: int = 10000, seed: int = 20270101) -> dict:
    rng = np.random.default_rng(seed)
    arms = sorted({a for b in blocks for a in b["arms"]} - {BASE})
    scen = sorted({b["scenario"] for b in blocks})
    res = dict(n_blocks=len(blocks), scenarios=scen, baseline=BASE, arms={})
    for arm in arms:
        row = {}
        for m, get in METRICS.items():
            per = [(b["scenario"], get(b["arms"][arm]) / get(b["arms"][BASE])) for b in blocks
                   if arm in b["arms"] and get(b["arms"][arm]) and get(b["arms"][BASE])]
            if not per:
                continue
            by = {s: np.array([r for sc, r in per if sc == s]) for s in scen if any(sc == s for sc, _ in per)}
            boots = np.empty(n_boot)
            for i in range(n_boot):
                sample = np.concatenate([v[rng.integers(len(v), size=len(v))] for v in by.values()])
                boots[i] = _gm(sample)
            # with one block per scenario the stratified bootstrap has no variability to resample: no interval
            ci = ([float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
                  if any(len(v) > 1 for v in by.values()) else None)
            row[m] = dict(n=len(per), geomean=_gm([r for _, r in per]), ci95=ci,
                          per_scenario={s: dict(n=len(v), geomean=_gm(v)) for s, v in by.items()},
                          worst_scenario=max(_gm(v) for v in by.values()))
        res["arms"][arm] = row
    # drift: position in the randomized order against log ratio (elapsed), pooled over arms
    pos, lr = [], []
    for b in blocks:
        base = b["arms"][BASE]["elapsed_s"]
        for i, a in enumerate(b["order"]):
            if a != BASE and a in b["arms"] and b["arms"][a].get("elapsed_s"):
                pos.append(i / max(1, len(b["order"]) - 1))
                lr.append(np.log(b["arms"][a]["elapsed_s"] / base))
    if len(pos) > 3:
        rp = np.argsort(np.argsort(pos)).astype(float)
        rl = np.argsort(np.argsort(lr)).astype(float)
        res["drift_spearman_position_vs_log_ratio"] = float(np.corrcoef(rp, rl)[0, 1])
        res["drift_n"] = len(pos)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prefix", action="append", help="block file prefix (repeatable); default: V2-B screen and expand")
    a = ap.parse_args(argv)
    res = summarize(load(a.blocks, tuple(a.prefix) if a.prefix else PREFIXES))
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(f"{'arm':28s} {'n':>3s} {'elapsed gm':>10s} {'95% CI':>17s} {'worst sc':>8s} {'itl p99':>8s} {'e2e p99':>8s}")
    for arm, r in sorted(res["arms"].items(), key=lambda kv: kv[1].get("elapsed", {}).get("geomean", 9)):
        e = r.get("elapsed", {})
        ci = f"[{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]" if e.get("ci95") else "n/a (1 per sc)"
        print(f"{arm:28s} {e.get('n', 0):3d} {e.get('geomean', float('nan')):10.3f} "
              f"{ci:>17s} {e['worst_scenario']:8.3f} "
              f"{r.get('itl_p99', {}).get('geomean', float('nan')):8.3f} {r.get('e2e_p99', {}).get('geomean', float('nan')):8.3f}")
    if "drift_spearman_position_vs_log_ratio" in res:
        print(f"drift: spearman(position, log ratio) = {res['drift_spearman_position_vs_log_ratio']:.3f} over {res['drift_n']}")


if __name__ == "__main__":
    main()
