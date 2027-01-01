"""Recompute every number quoted in the paper from committed result files.

Reads only committed files (results/summary, results/v2). Writes one JSON file and prints a
human-readable report. Run from the repository root:

    python paper/scripts/paper_numbers.py --out paper/data/numbers.json

The V2 development numbers are selection data from single-seed screening blocks; the script
reports them descriptively and never as a decision.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path


def gm(xs):
    xs = [float(x) for x in xs]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one match for {pattern}, got {hits}")
    return hits[0]


def v1_sealed():
    d = one("results/summary/qwen-*")
    rows = list(csv.DictReader(open(f"{d}/pairs.csv")))
    out = {"n_pairs": len(rows), "classes": {}}
    allr = []
    for cls in ("fixed", "stable", "shift"):
        sel = [r for r in rows if r["workload"] == cls]
        t = [float(r["candidate_time"]) / float(r["baseline_time"]) for r in sel]
        allr += t
        out["classes"][cls] = dict(
            n=len(t), time_ratio_gm=gm(t), time_ratio_min=min(t), time_ratio_max=max(t),
            slower_sets=sum(v > 1 for v in t),
            p95_ratio_gm=gm(float(r["candidate_p95"]) / float(r["baseline_p95"]) for r in sel),
            p99_ratio_gm=gm(float(r["candidate_p99"]) / float(r["baseline_p99"]) for r in sel))
    out["all"] = dict(n=len(allr), time_ratio_gm=gm(allr), slower_sets=sum(v > 1 for v in allr))
    gate = json.load(open(f"{d}/gate.json"))
    out["gate_decision"] = gate["result"]["decision"]
    out["gate_correctness"] = gate["correctness"]
    q = json.load(open(f"{d}/quality.json"))
    out["quality"] = dict(per_arm=q["per_arm"], paired=q["paired"], margins=q["margins"], verdict=q["verdict"])
    return out


def v1_development():
    d = one("results/summary/qwen-*")
    fz = json.load(open(f"{d}/frozen.json"))
    out = {}
    for stage, st in fz["stages"].items():
        items = st.items() if stage == "D" else [("all", st)]
        for budget, s in items:
            key = f"{stage}{'' if budget == 'all' else budget}"
            out[key] = dict(reference=s.get("reference"), selected=s.get("selected"), arms={})
            for arm, c in s["comparisons"].items():
                out[key]["arms"][arm] = dict(time_gain_pct=c["time_gain"], imbalance_change_pct=c.get("imbalance_change_pct"),
                                             itl_p95_degradation_pct=c.get("itl_p95_degradation"), qualifies=c["qualifies"])
    for k in ("strongest_baseline", "arms", "selected_label", "viable_change", "budget"):
        out[k] = fz.get(k)
    cal = {}
    for m in ("qwen", "mixtral"):
        c = json.load(open(one(f"results/summary/{m}-*") + "/calibration.json"))
        cal[m] = dict(cost=c["cost"], H=c.get("H"), H_note=c.get("H_note"), move_ms=c.get("move_ms"),
                      per_step_saving_ms=c.get("per_step_saving_ms"), persistence=c.get("persistence"),
                      phases={k: {p: v["mean"] for p, v in c[k]["moe"]["phase_ms"].items()}
                              | {"imbalance_mean": c[k]["moe"]["imbalance"]["mean"],
                                 "remote_fraction": c[k]["moe"]["remote_fraction"]}
                              for k in c if "/" in k})
    out["calibration"] = cal
    ms = list(csv.DictReader(open(one("results/summary/mixtral-*") + "/sets.csv")))
    by = {}
    for r in ms:
        by.setdefault((r["set"], r["scenario"]), {})[r["arm"]] = r
    mx = {}
    for arm in ("X-noreplica", "X-dispatch", "X-joint"):
        for sc in ("fixed", "shift"):
            pairs = [(v[arm], v["X-baseline"]) for (s, scn), v in by.items() if scn == sc and arm in v and "X-baseline" in v]
            mx[f"{arm}/{sc}"] = dict(n=len(pairs), time_ratio_gm=gm(float(a["elapsed_s"]) / float(b["elapsed_s"]) for a, b in pairs),
                                     imbalance_ratio_gm=gm(float(a["imbalance_mean"]) / float(b["imbalance_mean"]) for a, b in pairs))
    out["mixtral_vs_replica_hash_baseline"] = mx
    return out


def v2_correctness():
    v = json.load(open("results/v2/correctness/verdict.json"))
    return dict(outcome=v["outcome"], D4={k: x["D4"] for k, x in v["D"].items()}, M1=v["M1"], backend=v["backend"],
                v1_replication=v["v1_replication_ep_bf16_vs_S16"], H={k: x["status"] for k, x in v["H"].items() if isinstance(x, dict) and "status" in x})


def arms_of(block):
    return block["result"]["arms"]


def v2_dev():
    root = Path("results/v2/dev")
    if not root.exists():
        return {"status": "missing"}
    out = {"cost_v2": json.load(open(root / "calib/cost_v2.json")),
           "selftest_triton": json.load(open(root / "a0/selftest_triton.json"))}
    topo = json.load(open(root / "a0/topo_nccl.json"))
    out["nccl"] = dict(version=topo.get("nccl"), host_sync_roundtrip_ms=topo.get("host_sync_roundtrip_ms"),
                       ops={o["name"]: dict(ms=o["ms"], bytes_per_rank=o["bytes_per_rank"], algbw_GBps=o.get("algbw_GBps")) for o in topo["ops"]})
    eq = json.load(open(root / "blocks/v2a-equiv.json"))["result"]["agreement"]
    out["equiv"] = {k: dict(n=x["n"], flips=x["top1_disagree_nontie"], kl_mean=x["kl_mean"], near_ties=x["near_ties"]) for k, x in eq.items()}
    # development screening and sweeps: ratio of fixed-work elapsed time to the V1 primary arm of the same block
    blocks = {}
    for p in sorted((root / "blocks").glob("v2b-*.json")):
        b = json.load(open(p))
        a = arms_of(b)
        ref = next((n for n in a if n.endswith("v1-primary")), None)
        row = {"scenario": b["block"].get("scenario"), "rate": b["block"].get("rate"), "budget": b["block"].get("budget"),
               "seed": b["block"].get("seed"), "reference": ref, "arms": {}}
        for n, s in a.items():
            if "elapsed_s" not in s:
                continue
            row["arms"][n] = dict(elapsed_s=s["elapsed_s"], ratio=(s["elapsed_s"] / a[ref]["elapsed_s"]) if ref else None,
                                  imbalance_mean=s.get("moe", {}).get("imbalance", {}).get("mean"),
                                  remote_fraction=s.get("moe", {}).get("remote_fraction"))
        blocks[p.stem] = row
    out["blocks"] = blocks
    screen = [b for k, b in blocks.items() if k.startswith("v2b-screen-")]
    names = sorted({n for b in screen for n in b["arms"]})
    out["screen_summary"] = {n: dict(n_scenarios=sum(n in b["arms"] for b in screen),
                                     ratio_gm=gm(b["arms"][n]["ratio"] for b in screen if n in b["arms"]),
                                     ratio_min=min(b["arms"][n]["ratio"] for b in screen if n in b["arms"]),
                                     ratio_max=max(b["arms"][n]["ratio"] for b in screen if n in b["arms"]),
                                     faster_than_v1_primary=sum(b["arms"][n]["ratio"] < 1 for b in screen if n in b["arms"]))
                             for n in names}
    # decode phase profile: per arm and token bucket, mean over ranks (weighted by calls) of GPU phase means
    prof = json.load(open(root / "blocks/v2a-profile-decode.json"))
    pa = {}
    for n, s in prof["result"]["arms"].items():
        if "per_rank" not in s:
            continue
        buckets = {}
        for rk in s["per_rank"]:
            for bk, agg in rk.get("agg", {}).items():
                if "gpu" not in agg:
                    continue
                acc = buckets.setdefault(bk, {"n": 0, "gpu": {}, "total_gpu_ms": 0.0, "tokens": 0.0, "active": 0.0})
                w = agg["n"]
                acc["n"] += w
                acc["total_gpu_ms"] += w * agg["total_gpu_ms"]
                acc["tokens"] += w * agg["tokens"]
                acc["active"] += w * agg["active"]
                for ph, v in agg["gpu"].items():
                    acc["gpu"][ph] = acc["gpu"].get(ph, 0.0) + w * v["mean"]
        for bk, acc in buckets.items():
            w = max(acc["n"], 1)
            buckets[bk] = dict(n=acc["n"], total_gpu_ms=acc["total_gpu_ms"] / w, tokens=acc["tokens"] / w,
                               active=acc["active"] / w, gpu={ph: v / w for ph, v in acc["gpu"].items()})
        r0 = s["per_rank"][0].get("agg", {}).get("t17-256", {})
        pa[n] = dict(elapsed_s=s.get("elapsed_s"), buckets=buckets,
                     rank0_t17_256=dict(n=r0.get("n"), gpu={ph: dict(mean=v["mean"], p50=v["p50"]) for ph, v in r0.get("gpu", {}).items()}))
    out["profile_decode"] = pa
    mb = json.load(open(root / "a0/microbench.json"))["rows"]
    out["microbench_rank_devices"] = len(json.load(open(root / "a0/microbench.json"))["meta"])
    keep = {}
    for r in mb:
        k = f'{r["policy"]}|{r["backend"]}|budget{r["budget"]}|T{r["T"]}'
        keep.setdefault(k, []).append(r)
    out["microbench"] = {k: dict(n=len(v), decide_ms=sum(x["decide_ms"] for x in v) / len(v),
                                 decide_pack_ms=(sum(x["decide_pack_ms"] for x in v if "decide_pack_ms" in x) / max(1, sum("decide_pack_ms" in x for x in v))) if any("decide_pack_ms" in x for x in v) else None,
                                 decide_kernels=v[0]["decide_kernels"], decide_syncs=max(x["decide_syncs"] for x in v))
                         for k, v in keep.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = dict(v1_sealed=v1_sealed(), v1_development=v1_development(), v2_correctness=v2_correctness(), v2_dev=v2_dev())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, sort_keys=True))
    s = res["v1_sealed"]
    print("V1 sealed", s["gate_decision"], {k: round(v["time_ratio_gm"], 4) for k, v in s["classes"].items()}, round(s["all"]["time_ratio_gm"], 4))
    v2 = res["v2_dev"]
    if v2.get("status") != "missing":
        print("cost_v2", v2["cost_v2"])
        print("triton selftest", v2["selftest_triton"])
        print("nccl", v2["nccl"]["version"], "host sync ms", v2["nccl"]["host_sync_roundtrip_ms"])
        for k, o in v2["nccl"]["ops"].items():
            print(f"  nccl {k:28s} {o['ms']:.4f} ms  {o['bytes_per_rank']} B")
        for k, e in sorted(v2["equiv"].items()):
            print(f"  equiv {k:28s} flips={e['flips']} kl={e['kl_mean']:.6f} n={e['n']}")
        for k, b in v2["blocks"].items():
            print(k, "ref", b["reference"], " ".join(f"{n.replace('B16-', '').replace('B', '')}={a['ratio']:.3f}" for n, a in sorted(b["arms"].items()) if a["ratio"]))
        for n, x in sorted(v2["screen_summary"].items(), key=lambda t: t[1]["ratio_gm"]):
            print(f"  screen {n:28s} gm={x['ratio_gm']:.4f} [{x['ratio_min']:.3f},{x['ratio_max']:.3f}] faster_in={x['faster_than_v1_primary']}/{x['n_scenarios']}")
        for n, a in v2["profile_decode"].items():
            for bk, b in sorted(a["buckets"].items()):
                print(f"  profile {n:28s} {bk:8s} n={b['n']} total={b['total_gpu_ms']:.3f} ms tokens={b['tokens']:.1f} active={b['active']:.2f} " +
                      " ".join(f"{ph}={v:.3f}" for ph, v in b["gpu"].items()))
            print(f"  profile rank0 t17-256 {n}: " + " ".join(f"{ph}={v['mean']:.3f}/{v['p50']:.3f}" for ph, v in a["rank0_t17_256"]["gpu"].items()))
        for k, m in sorted(v2["microbench"].items()):
            if "budget16" in k and ("T16" in k or "T128" in k):
                print(f"  microbench {k:44s} decide={m['decide_ms']:.4f} decide+pack={m['decide_pack_ms']} kernels={m['decide_kernels']} syncs={m['decide_syncs']}")


if __name__ == "__main__":
    main()
