"""Check that HTTP benchmark exports from different engines measured the same thing before comparing them.

    python -m expertflow.bench.crosscheck vllm/closed-c8.json expertflow/closed-c8.json [--json]

Checks (each reported as ok / mismatch / unknown):

* workload: same workload hash, request count, arrival process, rate, burstiness and concurrency;
* request: same endpoint, served model name, temperature, top_p, seed, ignore_eos and include_usage;
* budgets: per request, the same max_tokens in every export;
* prompt_tokens: per request, the same server-reported prompt token count in every export (the tokenizer and chat
  template produce identical prompts); requests that failed in any export are skipped and counted;
* output_tokens: with ignore_eos, every successful request generated exactly max_tokens;
* evidence: every successful request has server usage and a finish reason or [DONE];
* hardware and precision: the same GPU name, GPU count, dtype and model revision in ``manifest.engine_info``
  (written by slurm/v3/baseline-serving.sbatch); unknown when an export has no engine_info.

Exit status 0 when nothing is a mismatch (unknown is allowed and listed), 1 otherwise. A pass means the inputs match;
it does not say anything about statistical significance or output quality.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(p: str) -> dict:
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    m = d.get("manifest") or {}
    if m.get("tool") != "expertflow.bench" or m.get("schema") != 1 or m.get("mode") != "http":
        raise ValueError(f"{p}: not an expertflow.bench schema 1 HTTP export")
    if not d.get("runs"):
        raise ValueError(f"{p}: no runs")
    return d


def _gen(m: dict) -> dict:
    g = m.get("generation")
    if g:
        return g
    c = m.get("config") or {}
    return dict(temperature=c.get("temperature"), top_p=c.get("top_p"), seed=c.get("seed"),
                ignore_eos=c.get("ignore_eos", False), include_usage=not c.get("no_usage", False),
                endpoint=c.get("endpoint"), model=c.get("model"))


def _same(values: list) -> str:
    vs = [json.dumps(v, sort_keys=True) for v in values]
    return "ok" if len(set(vs)) == 1 else "mismatch"


def crosscheck(paths: list[str]) -> dict:
    if len(paths) < 2:
        raise ValueError("give at least two exports")
    data = [_load(p) for p in paths]
    ms = [d["manifest"] for d in data]
    checks: dict = {}
    wl_keys = ("hash", "n", "arrival", "rate", "burstiness", "concurrency", "kind", "shift_lens")
    checks["workload"] = {k: dict(status=_same([m["workload"].get(k) for m in ms]),
                                  values=[m["workload"].get(k) for m in ms]) for k in wl_keys}
    gens = [_gen(m) for m in ms]
    checks["request"] = {k: dict(status=_same([g.get(k) for g in gens]), values=[g.get(k) for g in gens])
                         for k in ("endpoint", "model", "temperature", "top_p", "seed", "ignore_eos", "include_usage")}
    # per-request comparisons use the first run (repeat 0) of each export
    recs = [{r["idx"]: r for r in (d["runs"][0].get("records") or [])} for d in data]
    if not all(recs):
        checks["records"] = dict(status="unknown", reason="an export has no per-request records (--no-records)")
    else:
        idx = sorted(set.intersection(*[set(r) for r in recs]))
        missing = sum(len(r) for r in recs) - len(idx) * len(recs)
        budgets = sum(1 for i in idx if len({r[i].get("max_tokens") for r in recs}) > 1)
        unknown_budget = sum(1 for i in idx if any(r[i].get("max_tokens") is None for r in recs))
        both_ok = [i for i in idx if all(r[i].get("error") is None for r in recs)]
        p_unknown = sum(1 for i in both_ok if any(r[i].get("n_prompt") is None for r in recs))
        p_bad = [i for i in both_ok if all(r[i].get("n_prompt") is not None for r in recs)
                 and len({r[i]["n_prompt"] for r in recs}) > 1]
        checks["budgets"] = dict(status="unknown" if unknown_budget else ("ok" if not budgets and not missing
                                                                          else "mismatch"),
                                 differing=budgets, unrecorded=unknown_budget, unmatched_records=missing)
        checks["prompt_tokens"] = dict(status="mismatch" if p_bad else ("unknown" if p_unknown or not both_ok
                                                                         else "ok"),
                                       compared=len(both_ok) - p_unknown, differing=len(p_bad),
                                       examples=[{"idx": i, "n_prompt": [r[i]["n_prompt"] for r in recs]}
                                                 for i in p_bad[:5]],
                                       skipped_failed=len(idx) - len(both_ok))
        ev_bad = [sum(1 for r in rs.values() if r.get("error") is None
                      and not (r.get("usage") and (r.get("finish") or r.get("done")))) for rs in recs]
        checks["evidence"] = dict(status="ok" if not any(ev_bad) else "mismatch", lacking=ev_bad)
        if all(g.get("ignore_eos") for g in gens):
            short = [sum(1 for r in rs.values() if r.get("error") is None and r.get("usage")
                         and r.get("max_tokens") is not None and r["n_out"] != r["max_tokens"]) for rs in recs]
            checks["output_tokens"] = dict(status="ok" if not any(short) else "mismatch", not_equal_budget=short)
        else:
            checks["output_tokens"] = dict(status="unknown",
                                           reason="ignore_eos not set everywhere: output lengths may differ")
    infos = [m.get("engine_info") or {} for m in ms]
    hw = {}
    for k in ("gpu_name", "gpu_count", "dtype", "model_revision", "tokenizer_sha256"):
        vals = [i.get(k) for i in infos]
        hw[k] = dict(status="unknown" if any(v is None for v in vals) else _same(vals), values=vals)
    checks["hardware_precision"] = hw
    failures = [sum(r["summary"]["failed"] for r in d["runs"]) for d in data]

    def statuses(x):
        if isinstance(x, dict) and "status" in x:
            yield x["status"]
        elif isinstance(x, dict):
            for v in x.values():
                yield from statuses(v)

    st = list(statuses(checks))
    return dict(comparable="mismatch" not in st, unknown=st.count("unknown"),
                engines=[m.get("engine") for m in ms], inputs=[Path(p).name for p in paths], failed_requests=failures,
                checks=checks,
                note="inputs match or not; this is not a significance test and says nothing about output quality")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m expertflow.bench.crosscheck", description=__doc__.split("\n")[0])
    ap.add_argument("exports", nargs="+")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    a = ap.parse_args(argv)
    try:
        rep = crosscheck(a.exports)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        print(f"engines: {', '.join(str(e) for e in rep['engines'])}")
        for name, c in rep["checks"].items():
            if "status" in c:
                print(f"  {name:<20}{c['status']}")
            else:
                for k, v in c.items():
                    print(f"  {name + '.' + k:<20}{v['status']}")
        print("comparable" if rep["comparable"] else "NOT comparable", f"({rep['unknown']} unknown)")
    return 0 if rep["comparable"] else 1


if __name__ == "__main__":
    sys.exit(main())
