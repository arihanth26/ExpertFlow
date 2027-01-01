"""``python -m expertflow.bench``: offline (in-process engine) and HTTP benchmarks with JSON/CSV export.

    python -m expertflow.bench offline --fake --dispatch primary,round_robin --num-requests 64 --concurrency 4
    python -m expertflow.bench offline --model Qwen/Qwen3-30B-A3B-Instruct-2507 --dispatch primary,waterfill \\
        --workload synthetic --input-len 512 --output-len 128 --rate 2 --num-requests 200 --out results/bench/run1
    python -m expertflow.bench http --url http://127.0.0.1:8000 --model expertflow/fake-echo --concurrency 8

See docs/benchmarking.md for metric definitions.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
from typing import Optional, Sequence, get_args

from ..api_types import DispatchPolicy, EngineConfig, MoEConfig
from . import offline as OFF
from . import workload as W
from .hardware import GpuSampler, host_info
from .report import export, manifest
from .stats import cost_estimate, summarize

POLICIES = tuple(get_args(DispatchPolicy))


def _add_common(p: argparse.ArgumentParser):
    w = p.add_argument_group("workload")
    w.add_argument("--workload", default="fixed", choices=["fixed", "synthetic", "jsonl", "shift"])
    w.add_argument("--dataset", help="JSONL file for --workload jsonl")
    w.add_argument("--shift-lens", default=None,
                   help="--workload shift: comma-separated prompt lengths in words, one per consecutive phase")
    w.add_argument("--num-requests", type=int, default=32)
    w.add_argument("--input-len", type=int, default=256, help="synthetic prompt length in words")
    w.add_argument("--output-len", type=int, default=128, help="max tokens per request")
    w.add_argument("--len-jitter", type=float, default=0.0, help="synthetic lengths vary by +/- this fraction")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--warmup", type=int, default=2, help="warmup requests per run (excluded from results)")
    w.add_argument("--repeats", type=int, default=1, help="repeat the run; policy order alternates (ABBA)")
    a = p.add_argument_group("arrivals")
    a.add_argument("--rate", type=float, default=None,
                   help="open loop: Poisson arrivals at this many requests/s ('inf' = all at t=0)")
    a.add_argument("--burstiness", type=float, default=1.0,
                   help="open loop: gamma shape of the inter-arrival gaps (1 = Poisson, < 1 = bursty, same mean rate)")
    a.add_argument("--concurrency", type=int, default=1,
                   help="closed loop: requests in flight; open loop: cap on requests in flight")
    g = p.add_argument_group("generation")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--top-p", type=float, default=None)
    s = p.add_argument_group("reporting")
    s.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    s.add_argument("--slo-tpot-ms", type=float, default=100.0)
    s.add_argument("--num-gpus", type=int, default=None, help="GPUs serving the run (for tok/s/GPU and cost)")
    s.add_argument("--gpu-hour-usd", type=float, default=None, help="price per GPU-hour for a cost estimate")
    s.add_argument("--out", default=None, help="output path prefix; writes <out>.json and <out>.csv")
    s.add_argument("--label", default=None)
    s.add_argument("--no-records", action="store_true", help="omit per-request records from the JSON")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m expertflow.bench", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    o = sub.add_parser("offline", help="drive an in-process engine (no HTTP)")
    e = o.add_argument_group("engine")
    e.add_argument("--model")
    e.add_argument("--revision")
    e.add_argument("--fake", action="store_true", help="use the deterministic FakeEngine (no model, no GPU)")
    e.add_argument("--fake-token-delay", type=float, default=0.001)
    e.add_argument("--dispatch", default="primary",
                   help=f"comma-separated policies to compare: {','.join(POLICIES)}")
    e.add_argument("--placement", default="uniform", choices=["uniform", "prefix", "eplb", "peak"])
    e.add_argument("--expert-load", help="calibration-only .npy counts for fitted placement")
    e.add_argument("--preflight", action="store_true", help="check inputs and workload without loading the model")
    e.add_argument("--extra-slots", type=int, default=0)
    e.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    e.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    e.add_argument("--max-batch-size", type=int, default=16)
    e.add_argument("--max-seq-len", type=int, default=4096)
    e.add_argument("--exec-mode", default="stream", choices=["stream", "batch"],
                   help="stream: one engine.stream per request; batch: engine.generate on lists")
    _add_common(o)
    h = sub.add_parser("http", help="load-test a running OpenAI-compatible server")
    h.add_argument("--url", default="http://127.0.0.1:8000")
    h.add_argument("--model", required=True, help="model name as served by /v1/models")
    h.add_argument("--endpoint", default="completions", choices=["completions", "chat"])
    h.add_argument("--api-key-env", default="EXPERTFLOW_API_KEY", help="environment variable holding the key")
    h.add_argument("--timeout", type=float, default=600.0)
    h.add_argument("--no-usage", action="store_true", help="do not request stream_options.include_usage")
    h.add_argument("--ignore-eos", action="store_true",
                   help="send ignore_eos=true (ExpertFlow, vLLM and SGLang extension) so every request generates "
                        "exactly max_tokens; equal work across engines")
    h.add_argument("--engine-label", default=None,
                   help="name of the serving engine (for example expertflow, vllm, sglang); recorded as "
                        "manifest.engine and in every rescore row")
    h.add_argument("--engine-info", default=None,
                   help="JSON file describing the server (versions, launch flags, GPU); copied into "
                        "manifest.engine_info")
    h.add_argument("--nvml-devices", default=None,
                   help="sample GPUs on this host (server on the same machine): 'all' = every NVML device visible "
                        "to this process (no CUDA context is created), 'cuda' = the CUDA devices visible to this "
                        "process matched by UUID (imports torch and creates a CUDA context), or explicit NVML "
                        "indices such as 0,1")
    _add_common(h)
    return p


def _shift_lens(a) -> Optional[list]:
    if not a.shift_lens:
        return None
    try:
        lens = [int(x) for x in a.shift_lens.split(",") if x.strip()]
    except ValueError:
        raise SystemExit("error: --shift-lens must be comma-separated integers") from None
    if not lens or min(lens) < 1:
        raise SystemExit("error: --shift-lens must be positive integers")
    return lens


def _items(a) -> list:
    if a.workload == "shift" and not a.shift_lens:
        raise SystemExit("error: --workload shift needs --shift-lens L1,L2,...")
    items = W.build(a.workload, a.num_requests, a.input_len, a.output_len, a.len_jitter, a.seed, a.dataset,
                    _shift_lens(a))
    if a.rate is not None:
        W.poisson_arrivals(items, a.rate, a.seed, a.burstiness)
    elif a.burstiness != 1.0:
        raise SystemExit("error: --burstiness applies to open-loop arrivals; pass --rate")
    return items


def _warm_items(a) -> list:
    return [W.Item(i, prompt=W.FIXED_PROMPTS[i % len(W.FIXED_PROMPTS)], max_tokens=min(8, a.output_len))
            for i in range(a.warmup)]


def _workload_info(a, items) -> dict:
    return dict(kind=a.workload, dataset=os.path.basename(a.dataset) if a.dataset else None, n=len(items),
                seed=a.seed, input_len=a.input_len if a.workload == "synthetic" else None, output_len=a.output_len,
                len_jitter=a.len_jitter, rate=a.rate, concurrency=a.concurrency,
                arrival=("closed_loop" if a.rate is None else "poisson" if a.burstiness == 1.0 else "gamma"),
                burstiness=a.burstiness if a.rate is not None else None, shift_lens=_shift_lens(a),
                hash=W.workload_hash(items))


def _engine_stats(eng) -> dict:
    try:
        st = eng.stats()
    except Exception as e:  # noqa: BLE001
        return {"state": "unavailable", "reason": f"stats() failed: {type(e).__name__}"}
    d = dataclasses.asdict(st) if dataclasses.is_dataclass(st) else dict(vars(st))
    # optional communication counters (not yet in EngineStats; reported when an engine provides them)
    for k in ("dispatch_bytes", "combine_bytes", "remote_fraction"):
        if hasattr(st, k):
            d[k] = getattr(st, k)
    return d


def _make_engine(a, policy: str):
    if a.fake:
        from ..server.fake_engine import FAKE_MODEL, FakeEngine  # noqa: PLC0415
        cfg = EngineConfig(model=FAKE_MODEL, device="cpu", max_batch_size=a.max_batch_size,
                           max_seq_len=a.max_seq_len, moe=MoEConfig(dispatch=policy))
        return FakeEngine(cfg, token_delay_s=a.fake_token_delay)
    from ..api import Engine  # noqa: PLC0415
    cfg = EngineConfig(model=a.model, revision=a.revision, dtype=a.dtype, device=a.device,
                       max_batch_size=a.max_batch_size, max_seq_len=a.max_seq_len,
                       moe=MoEConfig(dispatch=policy, placement=a.placement, extra_slots=a.extra_slots))
    return Engine.from_config(cfg, expert_load=a.expert_load)


def _print(runs: list) -> None:
    def f(x, nd=1):
        return "-" if x is None else f"{x:.{nd}f}"
    print(f"{'label':<14}{'dispatch':<12}{'rep':>4}{'ok/n':>9}{'out tok/s':>11}{'req/s':>8}{'TTFT p50':>10}"
          f"{'TTFT p99':>10}{'TPOT p50':>10}{'E2E p50':>10}{'SLO':>7}")
    for r in runs:
        s = r["summary"]
        slo = s.get("slo", {}).get("attainment")
        print(f"{str(r['label'])[:13]:<14}{str(r['dispatch'])[:11]:<12}{r['repeat']:>4}"
              f"{str(s['completed']) + '/' + str(s['requests']):>9}{f(s['output_tok_s']):>11}{f(s['req_s'], 2):>8}"
              f"{f(s['ttft_ms']['p50']):>10}{f(s['ttft_ms']['p99']):>10}{f(s['tpot_ms']['p50']):>10}"
              f"{f(s['e2e_ms']['p50']):>10}{'-' if slo is None else f'{slo:.0%}':>7}")


def _comparison(runs: list) -> dict:
    """Descriptive per-policy means over repeats, relative to the first policy. No significance test: use
    lab/gate.py (paired bootstrap) before claiming a difference."""
    by: dict = {}
    for r in runs:
        by.setdefault(r["dispatch"], []).append(r["summary"])

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    out = {}
    base = None
    for pol, ss in by.items():
        row = {"repeats": len(ss), "output_tok_s": mean([s["output_tok_s"] for s in ss]),
               "ttft_p50_ms": mean([s["ttft_ms"]["p50"] for s in ss]),
               "tpot_p50_ms": mean([s["tpot_ms"]["p50"] for s in ss]),
               "e2e_p50_ms": mean([s["e2e_ms"]["p50"] for s in ss])}
        if base is None:
            base = row
        row["output_tok_s_vs_first"] = (row["output_tok_s"] / base["output_tok_s"]
                                        if row["output_tok_s"] and base["output_tok_s"] else None)
        out[pol] = row
    return {"note": "descriptive only; no significance test; differences below run-to-run noise are not "
                    "evidence (see lab/gate.py for paired statistics)", "policies": out}


def _preflight(a, policies, items):
    if not policies or len(set(policies)) != len(policies):
        raise SystemExit("error: supply a nonempty list of distinct policies")
    if a.extra_slots < 0 or a.warmup < 0 or min(a.max_batch_size, a.max_seq_len) < 1:
        raise SystemExit("error: invalid slot, warmup or batch/sequence limits")
    if a.exec_mode == "batch" and a.rate is not None:
        raise SystemExit("error: batch mode ignores arrival times. Use --exec-mode stream with --rate")
    if a.exec_mode == "batch" and len({it.max_tokens for it in items}) > 1:
        raise SystemExit("error: mixed output budgets require --exec-mode stream")
    if a.fake and (a.placement != "uniform" or a.extra_slots):
        raise SystemExit("error: fake mode cannot evaluate placements")
    if a.placement == "uniform" and a.expert_load:
        raise SystemExit("error: uniform placement does not consume --expert-load")
    if a.placement != "uniform":
        if not a.expert_load:
            raise SystemExit("error: fitted placement needs --expert-load from calibration only")
        import numpy as np
        try:
            x = np.load(a.expert_load, mmap_mode="r", allow_pickle=False)
            if (not isinstance(x, np.ndarray) or x.ndim not in ((2, 3) if a.placement == "peak" else (2,))
                    or not x.size or x.dtype.kind not in "iuf" or not np.isfinite(x).all() or (x < 0).any()):
                raise ValueError("need a finite, nonnegative counts array of the appropriate shape")
        except (OSError, ValueError, EOFError) as exc:
            raise SystemExit(f"error: invalid --expert-load: {exc}") from exc
    if not a.fake and not a.extra_slots and any(p not in ("auto", "primary") for p in policies):
        print("warning: no extra slots. Replica dispatch has no alternate copies", file=sys.stderr)
    if len(items) < 100:
        print("warning: fewer than 100 requests cannot support request p99", file=sys.stderr)


def run_offline(a, argv) -> Optional[dict]:
    if not a.fake and not a.model:
        raise SystemExit("error: offline mode needs --model or --fake")
    policies = [p.strip() for p in a.dispatch.split(",") if p.strip()]
    bad = [p for p in policies if p not in POLICIES]
    if bad:
        raise SystemExit(f"error: unknown dispatch policies {bad}; choose from {POLICIES}")
    items = _items(a)
    _preflight(a, policies, items)
    if a.preflight:
        print(f"Input checks passed. Requests={len(items)} workload={W.workload_hash(items)} "
              "Model, world size, placement compatibility and hardware still require runtime checks.")
        return None
    runs = []
    eng, eng_policy = None, None
    try:
        for rep in range(a.repeats):
            order = policies if rep % 2 == 0 else list(reversed(policies))
            for pol in order:
                if eng is not None and eng_policy != pol and hasattr(eng, "set_dispatch"):
                    eng.set_dispatch(pol)
                    eng_policy = pol
                elif eng is None or eng_policy != pol:
                    if eng is not None:
                        eng.close()
                    eng, eng_policy = _make_engine(a, pol), pol
                    if not getattr(eng, "is_main_process", True):
                        # Engine.close in finally waits for rank zero and joins the worker.
                        return None
                if a.warmup:
                    OFF.run(eng, _warm_items(a), a.exec_mode, 1, a.temperature, a.top_p or 1.0, a.seed,
                            rid_prefix=f"warm-{pol}-{rep}")
                if hasattr(eng, "reset_stats"):
                    eng.reset_stats()
                sampler = None if a.fake else GpuSampler().start()
                records, elapsed = OFF.run(eng, items, a.exec_mode, a.concurrency, a.temperature, a.top_p or 1.0,
                                           a.seed, rid_prefix=f"bench-{pol}-{rep}")
                gpu = sampler.stop() if sampler else {
                    "devices": [], **{k: {"state": "unavailable", "reason": "FakeEngine (no GPU)"}
                                      for k in ("utilization", "memory", "energy")}}
                stats = _engine_stats(eng)
                n_gpus = a.num_gpus or (stats.get("world_size") if gpu.get("devices") else None)
                summary = summarize(records, elapsed, {"ttft_ms": a.slo_ttft_ms, "tpot_ms": a.slo_tpot_ms}, n_gpus)
                run = dict(label=a.label or ("fake" if a.fake else os.path.basename(a.model)), dispatch=pol,
                           repeat=rep, summary=summary, engine_stats=stats, gpu=gpu,
                           cost=cost_estimate(a.gpu_hour_usd, n_gpus, elapsed, summary["output_tokens"]))
                if not a.no_records:
                    run["records"] = records
                runs.append(run)
    finally:
        if eng is not None:
            eng.close()
    return dict(manifest=manifest("offline", vars(a), _workload_info(a, items), "fake" if a.fake else "expertflow",
                                  host_info(), argv),
                runs=runs, comparison=_comparison(runs))


def run_http(a, argv) -> dict:
    from . import http_load as H  # noqa: PLC0415
    items = _items(a)
    if a.engine_label is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}", a.engine_label):
        raise SystemExit("error: --engine-label must be 1-64 characters of letters, digits, '.', '_', '+' or '-'")
    engine_info = None
    if a.engine_info:
        try:
            with open(a.engine_info, encoding="utf-8") as f:
                engine_info = json.load(f)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"error: cannot read --engine-info: {exc}") from None
        if not isinstance(engine_info, dict):
            raise SystemExit("error: --engine-info must hold a JSON object")
    key = os.environ.get(a.api_key_env) if a.api_key_env else None
    runs = []
    for rep in range(a.repeats):
        if a.warmup:
            H.run(a.url, a.model, _warm_items(a), a.endpoint, 1, key, a.timeout, a.temperature, a.top_p, None,
                  not a.no_usage, a.ignore_eos)
        if not a.nvml_devices:
            sampler = None
        elif a.nvml_devices == "cuda":
            sampler = GpuSampler(None).start()       # this process's CUDA devices, matched by UUID
        elif a.nvml_devices == "all":
            sampler = GpuSampler("all").start()      # every NVML device visible here (no CUDA context)
        else:
            sampler = GpuSampler([int(x) for x in a.nvml_devices.split(",")]).start()
        records, elapsed, flags = H.run(a.url, a.model, items, a.endpoint, a.concurrency, key, a.timeout,
                                        a.temperature, a.top_p, a.seed, not a.no_usage, a.ignore_eos)
        unavailable = {"state": "unavailable", "reason": "not sampled (pass --nvml-devices on the server host)"}
        gpu = sampler.stop() if sampler else {"devices": [], "utilization": unavailable, "memory": unavailable,
                                              "energy": unavailable}
        summary = summarize(records, elapsed, {"ttft_ms": a.slo_ttft_ms, "tpot_ms": a.slo_tpot_ms}, a.num_gpus)
        summary.update(flags)
        run = dict(label=a.label or a.engine_label or "http", dispatch="server", repeat=rep, summary=summary,
                   gpu=gpu, cost=cost_estimate(a.gpu_hour_usd, a.num_gpus, elapsed, summary["output_tokens"]))
        if not a.no_records:
            run["records"] = records
        runs.append(run)
    hw = host_info()
    hw["note"] = "client host; the server may run elsewhere"
    m = manifest("http", vars(a), dict(_workload_info(a, items), endpoint=a.endpoint, url=a.url,
                                       ignore_eos=a.ignore_eos),
                 a.engine_label or "http", hw, argv)
    m["generation"] = dict(temperature=a.temperature, top_p=a.top_p, seed=a.seed, ignore_eos=a.ignore_eos,
                           include_usage=not a.no_usage, endpoint=a.endpoint, model=a.model)
    if engine_info is not None:
        m["engine_info"] = engine_info
    return dict(manifest=m, runs=runs, comparison=_comparison(runs))


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = build_parser().parse_args(argv)
    if a.rate is not None and not (a.rate > 0):
        raise SystemExit("error: --rate must be > 0")
    if a.concurrency < 1 or a.num_requests < 1 or a.repeats < 1:
        raise SystemExit("error: --concurrency, --num-requests and --repeats must be >= 1")
    if a.rate is not None and math.isinf(a.rate) is False and a.rate > 1e6:
        raise SystemExit("error: --rate too large; use inf for all-at-once")
    result = run_offline(a, argv) if a.mode == "offline" else run_http(a, argv)
    if result is None:
        return 0
    _print(result["runs"])
    if a.out:
        jp, cp = export(result, a.out)
        print(f"wrote {jp} and {cp}")
    if any(r["summary"]["failed"] for r in result["runs"]):
        print("warning: some requests failed; see summary.errors", file=sys.stderr)
    return 0
