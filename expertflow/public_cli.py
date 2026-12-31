"""expertflow: command line for the ExpertFlow inference engine.

Examples:
  expertflow doctor                                   check Python, torch, CUDA, GPUs, MIG, NCCL
  expertflow models                                   supported model matrix
  expertflow generate "Hello" --max-new-tokens 16     tiny random demo model on CPU (no download)
  expertflow generate --model Qwen/Qwen3-30B-A3B-Instruct-2507 --stream "Explain MoE routing"
  torchrun --nproc_per_node=8 -m expertflow generate --model Qwen/Qwen3-30B-A3B-Instruct-2507 "Hi"
  expertflow inspect Qwen/Qwen3-30B-A3B-Instruct-2507 experts, top-k, layers, memory per rank
  expertflow inspect topology                         nvidia-smi topology and GPU peer access
  expertflow serve --model expertflow/tiny-random-moe --port 8000
  expertflow benchmark --help
  expertflow research status                          the research campaign CLI (same as `ef status`)

The default model, expertflow/tiny-random-moe, is a random untrained model for demonstrations and tests:
its output text is meaningless.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .api_types import ExpertFlowError

DEMO = "expertflow/tiny-random-moe"


def _out(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, default=str))
    else:
        for k, v in obj.items():
            print(f"{k:28s} {v}")


def _version() -> str:
    from . import __version__
    return __version__


# ------------------------------------------------------------------------------------------ engine options

def _add_engine_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("engine")
    g.add_argument("--model", default=DEMO, help=f"Hugging Face repo id, local checkpoint dir, or {DEMO} (default; random demo model)")
    g.add_argument("--revision", default=None, help="model revision (default: the revision pinned by ExpertFlow, if any)")
    g.add_argument("--dispatch", default="auto",
                   help="replica dispatch policy: auto (= primary, the safe default) or an explicit experimental policy "
                        "(hash, round_robin, local, greedy, waterfill)")
    g.add_argument("--placement", default="uniform", help="expert placement (uniform; others need --expert-load)")
    g.add_argument("--expert-load", default=None, help=".npy file with per-layer expert load for load-aware placement")
    g.add_argument("--extra-slots", type=int, default=0, help="replica slots per MoE layer across all ranks (needs >1 process)")
    g.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    g.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    g.add_argument("--max-batch-size", type=int, default=16, help="maximum concurrent sequences per rank")
    g.add_argument("--max-seq-len", type=int, default=4096, help="maximum prompt plus completion length")


def _engine_config(a):
    from .api_types import EngineConfig, MoEConfig
    return EngineConfig(model=a.model, revision=a.revision, dtype=a.dtype, device=a.device, max_batch_size=a.max_batch_size,
                        max_seq_len=a.max_seq_len,
                        moe=MoEConfig(dispatch=a.dispatch, placement=a.placement, extra_slots=a.extra_slots))


def _engine(a):
    from .api import Engine
    if a.model == DEMO:
        print(f"note: {DEMO} is a random untrained model; output text is meaningless.", file=sys.stderr)
    return Engine(_engine_config(a), expert_load=a.expert_load)


def _add_gen_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("generation")
    g.add_argument("--max-new-tokens", type=int, default=64)
    g.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default)")
    g.add_argument("--top-p", type=float, default=1.0)
    g.add_argument("--top-k", type=int, default=0)
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--stop", action="append", default=[], help="stop string (repeatable)")


def _gen_config(a):
    from .api_types import GenerationConfig
    return GenerationConfig(max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                            stop=tuple(a.stop), seed=a.seed)


# ------------------------------------------------------------------------------------------ commands

def cmd_version(a) -> int:
    info = {"expertflow": _version()}
    for mod in ("torch", "transformers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa
            info[mod] = "not installed"
    info["python"] = sys.version.split()[0]
    if a.json:
        _out(info, True)
    else:
        print(" ".join(f"{k} {v}" for k, v in info.items()))
    return 0


def cmd_doctor(a) -> int:
    import platform
    from .runtime.hardware import detect_hardware, dist_env, recommendations
    rep = {"expertflow": _version(), "python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        rep["torch"] = torch.__version__
    except Exception as e:  # noqa
        rep["torch"] = f"not importable: {e}"
        _out(rep, a.json)
        return 1
    try:
        import transformers
        rep["transformers"] = transformers.__version__
    except Exception:  # noqa
        rep["transformers"] = "not installed (required)"
    hw = detect_hardware(probe_peer=True)
    env = dist_env()
    rep.update(cuda_available=hw.cuda_available, cuda_version=hw.cuda_version, gpu_count=hw.device_count,
               gpus=[f"{g.index}: {g.name} ({g.total_memory_bytes / 2**30:.0f} GiB, sm_{g.capability[0]}{g.capability[1]})"
                     for g in hw.gpus],
               mig=hw.mig, mig_devices=hw.mig_devices, nccl=hw.nccl_version, bf16=hw.bf16_supported,
               peer_access=hw.peer_access, launcher=env.launcher, rank=env.rank, world_size=env.world_size,
               local_rank=env.local_rank)
    try:
        import torch.distributed as dist
        rep["gloo"] = bool(dist.is_available() and dist.is_gloo_available())
        rep["nccl_backend"] = bool(dist.is_available() and dist.is_nccl_available())
    except Exception:  # noqa
        pass
    rep["recommendations"] = recommendations(hw, env)
    if a.json:
        _out(rep, True)
    else:
        for k, v in rep.items():
            if k == "recommendations":
                print("recommendations:")
                for r in v:
                    print(f"  - {r}")
            elif k == "gpus":
                print(f"{'gpus':28s} {len(v)}")
                for g in v:
                    print(f"  {g}")
            else:
                print(f"{k:28s} {v}")
    return 0


def _read_prompts(a) -> list:
    prompts = []
    if a.prompt:
        prompts.append(a.prompt)
    if a.file:
        with open(a.file, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                if line.lstrip().startswith("{"):
                    rec = json.loads(line)
                    line = rec.get("prompt") or rec.get("text") or ""
                prompts.append(line)
    if not prompts:
        raise ExpertFlowError("give a prompt or --file (one prompt per line, or JSON lines with a \"prompt\" field)")
    return prompts


def cmd_generate(a) -> int:
    prompts = _read_prompts(a)
    if a.stream and len(prompts) > 1:
        raise ExpertFlowError("--stream takes a single prompt")
    eng = _engine(a)
    try:
        if not eng.is_main_process:
            return 0
        gen = _gen_config(a)
        if a.stream:
            p = prompts[0]
            it = eng.stream_chat([{"role": "user", "content": p}], gen) if a.chat else eng.stream(p, gen)
            last, n = None, 0
            for ev in it:
                sys.stdout.write(ev.text)
                sys.stdout.flush()
                n += ev.token_id >= 0
                last = ev
            sys.stdout.write("\n")
            if last is not None:
                print(f"[finish_reason={last.finish_reason} completion_tokens={n}]", file=sys.stderr)
            return 0
        if a.chat:
            res = [eng.chat([{"role": "user", "content": p}], gen) for p in prompts]
        else:
            res = eng.generate(prompts, gen)
        for p, r in zip(prompts, res):
            if a.json:
                print(json.dumps(dict(prompt=p, text=r.text, token_ids=r.token_ids, finish_reason=r.finish_reason,
                                      prompt_tokens=r.usage.prompt_tokens, completion_tokens=r.usage.completion_tokens,
                                      ttft_s=r.ttft_s, latency_s=r.latency_s)))
            else:
                if len(prompts) > 1:
                    print(f"### {p}")
                print(r.text)
                print(f"[finish_reason={r.finish_reason} prompt_tokens={r.usage.prompt_tokens} "
                      f"completion_tokens={r.usage.completion_tokens} latency={r.latency_s:.3f}s]", file=sys.stderr)
        return 0
    finally:
        eng.close()


def _forward(module: str, what: str, argv) -> int:
    import importlib
    try:
        fn = importlib.import_module(module).main
    except (ImportError, AttributeError) as e:
        print(f"error: {what} ({module}) is not available in this installation: {e}", file=sys.stderr)
        return 2
    try:
        rc = fn(list(argv))
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return int(rc or 0)


def cmd_serve(a) -> int:
    """Forward to the server command line; it binds 127.0.0.1 by default and refuses non-loopback binds
    without an API key."""
    return _forward("expertflow.server.serve", "the inference server", a.args)


def cmd_benchmark(a) -> int:
    return _forward("expertflow.bench.cli", "the benchmark tools", a.args)


def cmd_inspect(a) -> int:
    if a.target == "topology":
        return _inspect_topology(a)
    from . import demo_model
    from .api import _check_model_type
    from .models_registry import describe, estimate_memory, expert_bytes, find
    from transformers import AutoConfig
    if demo_model.is_demo(a.target):
        cfg = AutoConfig.from_pretrained(str(demo_model.ensure_demo_model()))
        rev = None
    else:
        e = find(a.target)
        rev = a.revision or (e.revision if e else None)
        cfg = AutoConfig.from_pretrained(a.target, revision=rev)
    d = describe(cfg)
    d["model"], d["revision"] = a.target, rev
    d["expert_bytes_bf16"] = expert_bytes(cfg, "bfloat16")
    mem = {}
    for w in (1, 2, 4, 8):
        try:
            m = estimate_memory(cfg, w, 0, "bfloat16")
            mem[f"world_{w}"] = f"{m['per_rank_bytes'] / 2**30:.2f} GiB per rank ({m['slots_per_rank']} expert slots per layer)"
        except Exception:  # noqa
            continue
    d["weights_bf16_per_rank"] = mem
    m1 = estimate_memory(cfg, 1, 0, "bfloat16")
    d["non_expert_bytes_bf16"] = m1["non_expert_bytes"]
    d["total_expert_bytes_bf16"] = m1["total_expert_bytes"]
    if demo_model.is_demo(a.target):
        d["note"] = demo_model.DEMO_NOTICE
    if a.json:
        _out(d, True)
    else:
        for k, v in d.items():
            if isinstance(v, dict):
                print(f"{k}:")
                for kk, vv in v.items():
                    print(f"  {kk:26s} {vv}")
            else:
                print(f"{k:28s} {v}")
    try:
        _check_model_type(cfg, a.target)
    except ExpertFlowError as e:
        print(f"warning: {e}", file=sys.stderr)
        return 1
    return 0


def _inspect_topology(a) -> int:
    from .runtime.hardware import detect_hardware, nvidia_smi_topology
    hw = detect_hardware(probe_peer=True)
    if a.json:
        _out(dict(hardware=hw.to_dict(), nvidia_smi_topo=nvidia_smi_topology()), True)
        return 0
    if not hw.cuda_available:
        print("No CUDA GPUs visible: nothing to inspect (the CPU path uses gloo between processes).")
        return 0
    print(f"{hw.device_count} GPU(s); MIG={hw.mig}; NCCL {hw.nccl_version}")
    for g in hw.gpus:
        print(f"  {g.index}: {g.name}  {g.total_memory_bytes / 2**30:.0f} GiB  PCI {g.pci_bus_id}")
    if hw.peer_access:
        n = len(hw.peer_access)
        print("peer access (row can access column):")
        print("     " + " ".join(f"{j:>3d}" for j in range(n)))
        for i, row in enumerate(hw.peer_access):
            print(f"  {i:>2d} " + " ".join("  -" if i == j else ("  Y" if v else "  N") for j, v in enumerate(row)))
    topo = nvidia_smi_topology()
    if topo:
        print("nvidia-smi topo -m:")
        print(topo)
    return 0


def cmd_models(a) -> int:
    from .models_registry import REGISTRY, SUPPORTED_MODEL_TYPES
    if a.json:
        print(json.dumps([e.to_dict() for e in REGISTRY], indent=2))
        return 0
    print(f"Supported architectures: {', '.join(SUPPORTED_MODEL_TYPES)}. Other checkpoints of these types should load "
          f"but are unverified.\n")
    hdr = f"{'name':30s} {'experts':>7s} {'top-k':>5s} {'layers':>6s} {'params':>8s} {'weights bf16':>12s}  revision"
    print(hdr)
    print("-" * len(hdr))
    for e in REGISTRY:
        print(f"{e.name:30s} {e.experts:7d} {e.top_k:5d} {e.layers:6d} {e.params_b:7.1f}B {e.weights_gb_bf16:9.1f} GB  {e.revision or '-'}")
    print()
    for e in REGISTRY:
        print(f"{e.name}: {e.repo}\n  verified: {e.verified}\n  {e.notes}")
    return 0


def cmd_profile(a) -> int:
    eng = _engine(a)
    try:
        if not eng.is_main_process:
            return 0
        from .api_types import GenerationConfig
        gen = GenerationConfig(max_new_tokens=a.max_new_tokens)
        prompts = [a.prompt] * a.batch
        eng.generate(prompts[:1], GenerationConfig(max_new_tokens=2))  # warm up
        eng.set_profiling(True)
        prof = None
        t = time.perf_counter()
        if a.torch_profiler:
            import torch.profiler as tp
            acts = [tp.ProfilerActivity.CPU] + ([tp.ProfilerActivity.CUDA] if eng.device.type == "cuda" else [])
            with tp.profile(activities=acts) as prof:
                res = eng.generate(prompts, gen)
        else:
            res = eng.generate(prompts, gen)
        wall = time.perf_counter() - t
        eng.set_profiling(False)
        rep = eng.profile_report()
        toks = sum(r.usage.completion_tokens for r in res)
        summary = dict(model=a.model, world_size=eng.world_size, dispatch=eng.dispatch, batch=a.batch,
                       completion_tokens=toks, wall_s=round(wall, 4), forward_ms=rep["forward_ms"],
                       forward_count=rep["forward_count"], moe_phase_ms_rank0=rep["moe_phase_ms"])
        if a.json:
            _out(summary, True)
        else:
            print(f"model {a.model}  world {eng.world_size}  dispatch {eng.dispatch}  batch {a.batch}")
            print(f"{toks} completion tokens in {wall:.3f} s (profiling adds synchronization; not a benchmark)")
            print("forward passes on rank 0 (ms total / count):")
            for k in rep["forward_ms"]:
                print(f"  {k:10s} {rep['forward_ms'][k]:10.2f} / {rep['forward_count'][k]}")
            if rep["moe_phase_ms"]:
                tot = sum(rep["moe_phase_ms"].values()) or 1.0
                print("MoE layer phases on rank 0 (ms total, share):")
                for k, v in rep["moe_phase_ms"].items():
                    print(f"  {k:14s} {v:10.2f}  {100 * v / tot:5.1f}%")
            if prof is not None:
                print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))
        return 0
    finally:
        eng.close()


def cmd_research(a) -> int:
    from . import cli as research_cli
    old = sys.argv
    sys.argv = ["ef"] + list(a.args)
    try:
        research_cli.main()
    except SystemExit as e:
        return int(e.code or 0) if not isinstance(e.code, str) else 1
    finally:
        sys.argv = old
    return 0


# ------------------------------------------------------------------------------------------ parser

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="expertflow", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-level", default=os.environ.get("EXPERTFLOW_LOG_LEVEL", "WARNING"),
                    help="Python logging level (default WARNING)")
    sp = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    RD = argparse.RawDescriptionHelpFormatter

    p = sp.add_parser("doctor", help="check the environment: torch, CUDA, GPUs, MIG, NCCL, peer access",
                      description="Report Python, torch, transformers, CUDA, GPUs, MIG slices, NCCL, GPU peer access and "
                                  "the launcher environment, with recommendations.\n\nExample:\n  expertflow doctor --json",
                      formatter_class=RD)
    p.add_argument("--json", action="store_true")
    p.set_defaults(f=cmd_doctor)

    p = sp.add_parser("generate", help="generate text from a prompt or a file of prompts",
                      description="Generate completions.\n\nExamples:\n"
                                  "  expertflow generate \"Hello\" --max-new-tokens 16\n"
                                  "  expertflow generate --file prompts.txt --json\n"
                                  "  expertflow generate --model Qwen/Qwen3-30B-A3B-Instruct-2507 --chat --stream \"Hi\"\n"
                                  "  torchrun --nproc_per_node=4 -m expertflow generate --model <repo> \"Hi\"\n\n"
                                  f"The default model ({DEMO}) is random and untrained: its output is meaningless.",
                      formatter_class=RD)
    p.add_argument("prompt", nargs="?", help="prompt text")
    p.add_argument("--file", help="file with one prompt per line (or JSON lines with a \"prompt\" field)")
    p.add_argument("--stream", action="store_true", help="print tokens as they are generated (single prompt)")
    p.add_argument("--chat", action="store_true", help="wrap the prompt as a user message with the chat template")
    p.add_argument("--json", action="store_true", help="one JSON object per prompt")
    _add_gen_args(p)
    _add_engine_args(p)
    p.set_defaults(f=cmd_generate)

    p = sp.add_parser("serve", help="start the OpenAI-compatible HTTP server; arguments go to expertflow.server",
                      description="Start the OpenAI-compatible inference server (python -m expertflow.server). All "
                                  "arguments are passed through: run `expertflow serve --help` for the server's options. "
                                  "It binds 127.0.0.1 by default and refuses other interfaces without an API key.\n\n"
                                  "Example:\n  expertflow serve --model expertflow/tiny-random-moe --device cpu --port 8000",
                      formatter_class=RD, add_help=False)
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(f=cmd_serve)

    p = sp.add_parser("benchmark", help="run the benchmark tools (expertflow.bench); arguments are passed through",
                      description="Run expertflow.bench with the remaining arguments.\n\nExample:\n"
                                  "  expertflow benchmark --help", formatter_class=RD, add_help=False)
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(f=cmd_benchmark)

    p = sp.add_parser("inspect", help="model architecture summary, or `inspect topology` for GPU interconnect",
                      description="Summarize a model's MoE architecture from its config (no weights are downloaded): "
                                  "layers, experts, top-k, bytes per expert and estimated weights per rank.\n"
                                  "`expertflow inspect topology` prints nvidia-smi topo -m and GPU peer access.\n\n"
                                  "Examples:\n  expertflow inspect expertflow/tiny-random-moe\n"
                                  "  expertflow inspect mistralai/Mixtral-8x7B-Instruct-v0.1\n  expertflow inspect topology",
                      formatter_class=RD)
    p.add_argument("target", help="model name or path, or the word 'topology'")
    p.add_argument("--revision", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(f=cmd_inspect)

    p = sp.add_parser("profile", help="time a few generation steps with per-phase MoE timers",
                      description="Run a short generation with ExpertFlow's per-phase MoE timers (router, dispatch, "
                                  "all-to-all, expert compute, combine). Add --torch-profiler for a torch profiler table. "
                                  "Profiling adds synchronization: use `expertflow benchmark` for performance numbers.\n\n"
                                  "Example:\n  expertflow profile --batch 4 --max-new-tokens 8", formatter_class=RD)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--torch-profiler", action="store_true")
    p.add_argument("--json", action="store_true")
    _add_engine_args(p)
    p.set_defaults(f=cmd_profile)

    p = sp.add_parser("models", help="supported model matrix", description="List supported and verified models.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(f=cmd_models)

    p = sp.add_parser("version", help="print versions")
    p.add_argument("--json", action="store_true")
    p.set_defaults(f=cmd_version)

    p = sp.add_parser("research", help="research campaign commands (forwards to `python -m expertflow.cli`)",
                      description="Forward to the research CLI (ef).\n\nExample:\n  expertflow research --help",
                      formatter_class=RD, add_help=False)
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(f=cmd_research)
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("research", "benchmark", "serve"):
        # forward everything after the subcommand untouched (argparse REMAINDER drops leading options)
        ns = argparse.Namespace(args=argv[1:])
        return {"research": cmd_research, "benchmark": cmd_benchmark, "serve": cmd_serve}[argv[0]](ns)
    ap = build_parser()
    a = ap.parse_args(argv)
    import logging
    logging.basicConfig(level=getattr(logging, str(a.log_level).upper(), logging.WARNING),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        return int(a.f(a) or 0)
    except ExpertFlowError as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
