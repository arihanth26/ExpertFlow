"""ExpertFlow Python API.

    from expertflow import Engine, GenerationConfig

    with Engine.from_pretrained("expertflow/tiny-random-moe") as engine:     # random demo model, CPU is fine
        print(engine.generate("Hello", GenerationConfig(max_new_tokens=16)).text)

Execution model
---------------
* One process per GPU. Every process builds the model with data-parallel attention and expert-parallel MoE
  layers (``expertflow.model.build``): each rank holds all non-expert weights and only its share of the experts.
  A single process (world size 1) runs the same MoE layer code without collectives, so the CPU path used by the
  tests exercises the same dispatch and combine logic.
* Rank 0 owns every user-facing call (generate, stream, chat, cancel, stats). Ranks other than 0 serve the
  collective steps in a background thread; on those ranks call ``engine.close()`` (or use ``with``), which
  returns once rank 0 has closed its engine. ``engine.is_main_process`` tells the two apart.
* Requests are scheduled with continuous batching (``expertflow.runtime``): new requests join between decode
  steps, finished ones leave immediately.

Dispatch policies: ``dispatch="auto"`` always resolves to the verified safe default ``"primary"`` (every token
goes to the primary copy of its expert). Other policies are experimental: they must be requested explicitly and
emit an ``ExperimentalFeatureWarning``. No policy changes which experts a token uses, only which copy runs it.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import typing
import uuid
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, cast

import torch

from .api_types import (SAFE_DEFAULT_DISPATCH, SAFE_DEFAULT_PLACEMENT, ConfigError, DispatchPolicy, EngineClosedError,
                        EngineConfig, EngineStats, ExpertFlowError, GenerationConfig, MoEConfig, ParallelConfig,
                        PlacementPolicy, Response, TokenEvent, UnsupportedHardwareError, UnsupportedModelError)
from .runtime.hardware import DistEnv, HardwareInfo, detect_hardware, dist_env

log = logging.getLogger("expertflow")

DISPATCH_POLICIES = tuple(typing.get_args(DispatchPolicy))
PLACEMENT_POLICIES = tuple(typing.get_args(PlacementPolicy))
DTYPES = ("auto", "bfloat16", "float16", "float32")
DEVICES = ("auto", "cuda", "cpu")
DISPATCH_INFO = ("global", "local", "stale")


class ExperimentalFeatureWarning(UserWarning):
    """Raised (as a warning) when an unverified dispatch or placement policy is requested explicitly."""


def _known_dispatch() -> tuple:
    extra = ()
    try:
        from . import dispatch as _d
        extra = tuple(getattr(_d, "POLICIES", ()))
    except Exception:  # optional hook provided by the dispatch module
        pass
    from .fixedcap import EXTRA_POLICIES  # count-free choosers ("lookup", "whole_uniform"), experimental
    return tuple(dict.fromkeys(DISPATCH_POLICIES + extra + EXTRA_POLICIES))


def resolve_dispatch(name: str) -> str:
    """Map a requested dispatch policy to the one that runs. "auto" is always the safe default."""
    if name not in _known_dispatch():
        raise ConfigError(f"unknown dispatch policy {name!r}; choose one of {', '.join(_known_dispatch())}")
    return SAFE_DEFAULT_DISPATCH if name == "auto" else name


def _check_execution(execution: str, policy: str, max_tokens: int = 64, compute: str = "dense") -> None:
    from .fixedcap import COMPUTES, COUNT_FREE, EXECS
    if execution not in EXECS:
        raise ConfigError(f"execution must be one of {EXECS}, got {execution!r}")
    if execution == "fixedcap":
        if policy not in COUNT_FREE:
            raise ConfigError(f"execution='fixedcap' needs a count-free dispatch ({', '.join(COUNT_FREE)}), got {policy!r}")
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ConfigError("fixedcap_max_tokens must be an integer >= 1")
        if compute not in COMPUTES:
            raise ConfigError(f"fixedcap_compute must be one of {COMPUTES}")


def validate_config(cfg: EngineConfig) -> None:
    """Static checks that need no model or hardware. Raises ConfigError."""
    if not isinstance(cfg, EngineConfig):
        raise ConfigError("config must be an expertflow.EngineConfig")
    if not isinstance(cfg.model, str) or not cfg.model.strip():
        raise ConfigError("model must be a non-empty string (Hugging Face repo id, local path or expertflow/tiny-random-moe)")
    if cfg.dtype not in DTYPES:
        raise ConfigError(f"dtype must be one of {DTYPES}, got {cfg.dtype!r}")
    if cfg.device not in DEVICES:
        raise ConfigError(f"device must be one of {DEVICES}, got {cfg.device!r}")
    if not isinstance(cfg.max_batch_size, int) or cfg.max_batch_size < 1:
        raise ConfigError("max_batch_size must be an integer >= 1")
    if not isinstance(cfg.max_seq_len, int) or cfg.max_seq_len < 2:
        raise ConfigError("max_seq_len must be an integer >= 2")
    m = cfg.moe
    resolve_dispatch(m.dispatch)
    if m.placement not in PLACEMENT_POLICIES:
        raise ConfigError(f"unknown placement {m.placement!r}; choose one of {', '.join(PLACEMENT_POLICIES)}")
    if not isinstance(m.extra_slots, int) or m.extra_slots < 0:
        raise ConfigError("extra_slots must be an integer >= 0")
    if m.dispatch_info not in DISPATCH_INFO:
        raise ConfigError(f"dispatch_info must be one of {DISPATCH_INFO}")
    if m.dispatch_rounds < 1:
        raise ConfigError("dispatch_rounds must be >= 1")
    _check_execution(m.execution, resolve_dispatch(m.dispatch), m.fixedcap_max_tokens, m.fixedcap_compute)
    p = cfg.parallel
    if p.world_size is not None and p.world_size < 1:
        raise ConfigError("parallel.world_size must be >= 1")
    if p.backend not in (None, "nccl", "gloo"):
        raise ConfigError("parallel.backend must be None, 'nccl' or 'gloo'")


# ------------------------------------------------------------------------------------------------- model files

def resolve_model_path(model: str, revision: Optional[str] = None, trust_remote_code: bool = False) -> tuple:
    """Return (local checkpoint path, transformers config, resolved revision). Downloads from the Hub if needed."""
    from transformers import AutoConfig
    from . import demo_model, models_registry
    if demo_model.is_demo(model):
        path = demo_model.ensure_demo_model()
        return path, AutoConfig.from_pretrained(str(path)), None
    if Path(model).expanduser().is_dir():
        path = Path(model).expanduser()
        try:
            cfg = AutoConfig.from_pretrained(str(path), trust_remote_code=trust_remote_code)
        except Exception as e:
            raise ConfigError(f"cannot read config.json in {path}: {e}") from e
        _check_model_type(cfg, model)
        return path, cfg, revision
    entry = models_registry.find(model)
    if revision is None and entry is not None and entry.revision:
        revision = entry.revision
        log.info("using pinned revision %s for %s", revision, model)
    try:
        cfg = AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=trust_remote_code)
    except Exception as e:
        raise ConfigError(f"cannot load the config of {model!r} (revision {revision}): {e}") from e
    _check_model_type(cfg, model)
    from huggingface_hub import snapshot_download
    local = snapshot_download(model, revision=revision,
                              allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt", "*.jinja"])
    return Path(local), cfg, revision


def _check_model_type(cfg, name: str) -> None:
    from .models_registry import SUPPORTED_MODEL_TYPES
    mt = getattr(cfg, "model_type", None)
    if mt not in SUPPORTED_MODEL_TYPES:
        raise UnsupportedModelError(f"{name}: model_type {mt!r} is not supported; ExpertFlow v0.1 supports "
                                    f"{', '.join(SUPPORTED_MODEL_TYPES)} (Qwen3-MoE and Mixtral)")


def _eos_ids(path: Path, tokenizer, model_config) -> list:
    ids = set()
    for src in (getattr(tokenizer, "eos_token_id", None), getattr(model_config, "eos_token_id", None)):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple)):
            ids.update(int(x) for x in src)
    gc = Path(path) / "generation_config.json"
    if gc.exists():
        import json
        e = json.loads(gc.read_text()).get("eos_token_id")
        if isinstance(e, int):
            ids.add(e)
        elif isinstance(e, list):
            ids.update(int(x) for x in e)
    return sorted(ids)


def _resolve_dtype(name: str, device: torch.device, hw: HardwareInfo) -> torch.dtype:
    if name == "auto":
        if device.type == "cpu":
            return torch.float32
        return torch.bfloat16 if hw.bf16_supported is not False else torch.float16
    if name == "bfloat16" and device.type == "cuda" and hw.bf16_supported is False:
        raise UnsupportedHardwareError("this GPU does not support bfloat16; use dtype='float16' or 'auto'")
    return getattr(torch, name)


# ------------------------------------------------------------------------------------------------- engine

class Engine:
    """Expert-parallel MoE inference engine (implements ``expertflow.api_types.EngineProtocol``).

    Thread safety: on rank 0 every public method may be called from several threads at once. Requests go through
    an internal submission queue to one scheduler thread, which batches concurrent requests together.
    """

    thread_safe = True

    def __init__(self, config: EngineConfig, *, expert_load=None):
        validate_config(config)
        self.config = config
        self._closed = False
        self._owns_pg = False
        self._frontend: Any = None
        self._worker_thread = None
        self._worker_error: Optional[BaseException] = None
        self._ctrl: Any = None
        self._lock = threading.Lock()

        # launcher and hardware --------------------------------------------------------------------
        import torch.distributed as dist
        env = dist_env()
        if dist.is_available() and dist.is_initialized():
            env = DistEnv(dist.get_rank(), dist.get_world_size(), env.local_rank, env.launcher)
        want = config.parallel.world_size
        if want is not None and want != env.world_size:
            raise ConfigError(f"world_size={want} requested but {env.world_size} process(es) were launched "
                              f"(launcher: {env.launcher}). Start one process per GPU, for example "
                              f"torchrun --nproc_per_node={want} script.py")
        if env.world_size > 1 and not config.parallel.expert_parallel:
            raise ConfigError("expert_parallel=False with more than one process is not supported in v0.1")
        self.dist = env
        self.rank, self.world_size = env.rank, env.world_size
        self.hardware = detect_hardware()
        hw = self.hardware
        if config.device == "cuda" and not hw.cuda_available:
            raise UnsupportedHardwareError("device='cuda' requested but no CUDA device is available")
        use_cuda = hw.cuda_available and config.device != "cpu"
        if use_cuda:
            if env.local_rank >= hw.device_count:
                raise UnsupportedHardwareError(f"local rank {env.local_rank} needs a GPU but only {hw.device_count} "
                                               f"are visible; launch at most {hw.device_count} processes per node")
            self.device = torch.device("cuda", env.local_rank if env.world_size > 1 else torch.cuda.current_device())
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")
        self.dtype = _resolve_dtype(config.dtype, self.device, hw)

        # policies --------------------------------------------------------------------------------
        m = config.moe
        self.dispatch = resolve_dispatch(m.dispatch)
        self.execution = m.execution
        if self.dispatch != SAFE_DEFAULT_DISPATCH:
            msg = (f"dispatch={self.dispatch!r} is experimental and has not passed the correctness and performance gates "
                   f"for this hardware; the safe default is {SAFE_DEFAULT_DISPATCH!r}")
            warnings.warn(msg, ExperimentalFeatureWarning, stacklevel=3)
            log.warning(msg)
        if m.execution != "ep":
            msg = (f"execution={m.execution!r} is experimental (docs/engine-fixedcap.md); the default is 'ep'")
            warnings.warn(msg, ExperimentalFeatureWarning, stacklevel=3)
            log.warning(msg)
        if m.extra_slots and env.world_size == 1:
            raise ConfigError("extra_slots > 0 needs more than one process: replicas live on other ranks")

        # distributed init ------------------------------------------------------------------------
        if env.world_size > 1:
            self._init_distributed(env)

        # model -----------------------------------------------------------------------------------
        from . import demo_model
        from . import model as mdl
        from .ep import EPContext
        self.is_demo = demo_model.is_demo(config.model)
        if self.is_demo and self.rank == 0:
            log.warning(demo_model.DEMO_NOTICE)
        path, hf_cfg, self.revision = resolve_model_path(config.model, config.revision, config.trust_remote_code)
        self.model_path = Path(path)
        E = mdl.num_experts(hf_cfg)
        layers = mdl.moe_layer_ids(hf_cfg)
        R, extra = env.world_size, m.extra_slots
        if (E + extra) % R:
            raise ConfigError(f"experts plus extra_slots ({E}+{extra}) must be divisible by the number of ranks ({R})")
        if extra > E * (R - 1):
            raise ConfigError(f"extra_slots={extra} exceeds the {E * (R - 1)} distinct replica positions available")
        if use_cuda:
            from .models_registry import estimate_memory
            dname = str(self.dtype).replace("torch.", "")
            est = estimate_memory(hf_cfg, R, extra, dname)["per_rank_bytes"]
            total = hw.gpus[self.device.index].total_memory_bytes
            if est > 0.95 * total:
                raise UnsupportedHardwareError(
                    f"{config.model} needs about {est / 2**30:.1f} GiB of weights per rank with {R} rank(s), more than the "
                    f"{total / 2**30:.1f} GiB of {hw.gpus[self.device.index].name}; use more GPUs (one process each)")
        self.placements = self._placements(m.placement, E, layers, R, extra, expert_load)
        self.ctx = EPContext(self.rank, R, self.device)
        t = time.monotonic()
        self.model, self.moe, self.hf_config = mdl.build(str(self.model_path), self.ctx, self.placements, dtype=self.dtype,
                                                         policy=self.dispatch, info=m.dispatch_info, rounds=m.dispatch_rounds,
                                                         exec=m.execution,
                                                         fixedcap=dict(max_tokens=m.fixedcap_max_tokens, compute=m.fixedcap_compute,
                                                                       graph=m.fixedcap_graph, round="pow2" if m.fixedcap_graph else "exact")
                                                         if m.execution == "fixedcap" else None)
        self.load_s = time.monotonic() - t
        if self.is_demo:
            self.tokenizer = demo_model.load_tokenizer(self.model_path)
        else:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), trust_remote_code=config.trust_remote_code)
        mpe = getattr(hf_cfg, "max_position_embeddings", None) or config.max_seq_len
        self.max_seq_len = min(config.max_seq_len, int(mpe))
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        self.eos_ids = _eos_ids(self.model_path, self.tokenizer, hf_cfg)

        from .runtime.batch import LocalBatch
        from .runtime.scheduler import Frontend, worker_loop
        self._batch = LocalBatch(self.model, self.moe, self.ctx, hf_cfg, self.tokenizer, self.eos_ids, self.max_seq_len, pad)
        if env.world_size > 1:
            dist.barrier(group=self._ctrl)
        if self.rank == 0:
            self._frontend = Frontend(self._batch, R, config.max_batch_size, self._ctrl, self.device,
                                      dispatch=self.dispatch, placement=m.placement)
        else:
            def _work():
                try:
                    worker_loop(self._batch, self.rank, R, self._ctrl, self.device)
                except BaseException as e:  # surfaced by close()
                    self._worker_error = e
                    log.exception("worker loop failed on rank %d", self.rank)
            self._worker_thread = threading.Thread(target=_work, name=f"expertflow-worker-{self.rank}", daemon=True)
            self._worker_thread.start()

    # ------------------------------------------------------------------ construction helpers
    @classmethod
    def from_pretrained(cls, model: str, revision: Optional[str] = None, expert_parallel: bool = True,
                        dispatch: str = "auto", placement: str = SAFE_DEFAULT_PLACEMENT, extra_slots: int = 0,
                        dtype: str = "auto", device: str = "auto", max_batch_size: int = 16, max_seq_len: int = 4096,
                        world_size: Optional[int] = None, backend: Optional[str] = None, dispatch_info: str = "global",
                        dispatch_rounds: int = 8, trust_remote_code: bool = False, expert_load=None,
                        execution: str = "ep", fixedcap_max_tokens: int = 64, fixedcap_compute: str = "dense",
                        fixedcap_graph: bool = False) -> "Engine":
        """Build an engine from a model name.

        model: Hugging Face repo id (Qwen3-MoE or Mixtral), a local checkpoint directory, or
            "expertflow/tiny-random-moe" (random untrained demo model, generated locally).
        dispatch: "auto" (resolves to "primary", the safe default) or an explicit experimental policy.
        placement: "uniform" (default); "prefix", "eplb" and "peak" need ``expert_load`` statistics.
        extra_slots: replica slots per MoE layer across all ranks (needs more than one process).
        expert_load: per-MoE-layer expert load, array-like [layers, experts] ([layers, steps, experts] for "peak")
            or a path to a .npy file.
        execution: "ep" (default) or the experimental "fixedcap" path (docs/engine-fixedcap.md); fixedcap_max_tokens,
            fixedcap_compute and fixedcap_graph (CUDA graph replay per layer, power-of-two capacities) configure it.
        """
        cfg = EngineConfig(model=model, revision=revision, dtype=cast(Any, dtype), device=cast(Any, device),
                           max_batch_size=max_batch_size,
                           max_seq_len=max_seq_len,
                           parallel=ParallelConfig(expert_parallel=expert_parallel, world_size=world_size, backend=backend),
                           moe=MoEConfig(dispatch=cast(Any, dispatch), placement=cast(Any, placement),
                                         extra_slots=extra_slots, dispatch_info=cast(Any, dispatch_info),
                                         dispatch_rounds=dispatch_rounds, execution=cast(Any, execution),
                                         fixedcap_max_tokens=fixedcap_max_tokens,
                                         fixedcap_compute=cast(Any, fixedcap_compute), fixedcap_graph=fixedcap_graph),
                           trust_remote_code=trust_remote_code)
        return cls(cfg, expert_load=expert_load)

    @classmethod
    def from_config(cls, config: EngineConfig, **kw) -> "Engine":
        """Same as ``Engine(config)``."""
        return cls(config, **kw)

    def _init_distributed(self, env: DistEnv) -> None:
        import torch.distributed as dist
        if not dist.is_initialized():
            if env.launcher == "srun" and not ("MASTER_ADDR" in os.environ and "MASTER_PORT" in os.environ):
                raise ConfigError("launched by srun: set MASTER_ADDR and MASTER_PORT (or use torchrun)")
            backend = self.config.parallel.backend or ("nccl" if self.device.type == "cuda" else "gloo")
            if self.hardware.mig:
                os.environ.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
            kw: dict[str, Any] = dict(backend=backend, rank=env.rank, world_size=env.world_size,
                      timeout=timedelta(minutes=int(os.environ.get("EF_NCCL_TIMEOUT_MIN", "30"))))
            if backend == "nccl":
                kw["device_id"] = self.device
            dist.init_process_group(**kw)
            self._owns_pg = True
        hours = float(os.environ.get("EF_CONTROL_TIMEOUT_HOURS", "168"))
        self._ctrl = dist.new_group(backend="gloo", timeout=timedelta(hours=hours))

    def _placements(self, kind, E, layers, R, extra, expert_load) -> dict:
        from . import placement as pl
        if kind == "uniform":
            return {l: pl.uniform(E, R, extra) for l in layers}
        if expert_load is None:
            raise ConfigError(f"placement={kind!r} needs expert load statistics: pass expert_load "
                              f"(array [moe_layers, experts], or a .npy path)")
        import numpy as np
        load = np.load(expert_load) if isinstance(expert_load, (str, Path)) else np.asarray(expert_load, dtype=float)
        if load.shape[0] != len(layers) or load.shape[-1] != E:
            raise ConfigError(f"expert_load must have shape [{len(layers)}, ..., {E}], got {load.shape}")
        msg = f"placement={kind!r} is fitted to the given expert_load; replicas are only used by non-primary dispatch"
        warnings.warn(msg, ExperimentalFeatureWarning, stacklevel=4)
        out = {}
        for i, l in enumerate(layers):
            if kind == "prefix":
                out[l] = pl.greedy_replicate(load[i], R, extra)
            elif kind == "eplb":
                out[l] = pl.eplb(load[i], R, extra)[0]
            elif kind == "peak":
                out[l] = pl.peak_only(load[i] if load.ndim == 3 else load[i][None], R, extra)
        return out

    # ------------------------------------------------------------------ properties
    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    @property
    def closed(self) -> bool:
        return self._closed

    def model_info(self) -> dict:
        from .models_registry import describe
        d = describe(self.hf_config)
        d.update(model=self.config.model, path=str(self.model_path), revision=self.revision, dtype=str(self.dtype),
                 device=str(self.device), world_size=self.world_size, dispatch=self.dispatch,
                 placement=self.config.moe.placement, extra_slots=self.config.moe.extra_slots, demo=self.is_demo,
                 max_seq_len=self.max_seq_len, load_s=self.load_s)
        return d

    def _check_usable(self) -> None:
        if self._closed:
            raise EngineClosedError("engine is closed")
        if self.rank != 0:
            raise ExpertFlowError(f"this is rank {self.rank}: only rank 0 accepts requests; other ranks serve "
                                  f"collective steps (check engine.is_main_process)")

    # ------------------------------------------------------------------ requests
    def _encode(self, prompt: str, chat: bool = False) -> list:
        """Token ids for a prompt. Special tokens (such as BOS) are added unless the text is a rendered chat
        template or already starts with the BOS token, so templated prompts never get a second BOS."""
        if not isinstance(prompt, str):
            raise ConfigError("prompt must be a string")
        bos = getattr(self.tokenizer, "bos_token", None)
        if bos and prompt.startswith(bos):
            chat = True
        ids = self.tokenizer(prompt, add_special_tokens=not chat)["input_ids"]
        return list(ids)

    def count_tokens(self, text: str) -> int:
        """Number of prompt tokens the engine would use for ``text`` in generate or stream."""
        return len(self._encode(text))

    def _start(self, ids: list, gen: Optional[GenerationConfig], request_id: Optional[str] = None):
        self._check_usable()
        gen = gen if gen is not None else GenerationConfig()
        if not isinstance(gen, GenerationConfig):
            raise ConfigError("config must be an expertflow.GenerationConfig")
        gen.validate()
        if isinstance(gen.stop, str):
            import dataclasses
            gen = dataclasses.replace(gen, stop=(gen.stop,))
        if not ids:
            raise ConfigError("prompt is empty after tokenization")
        if len(ids) >= self.max_seq_len:
            raise ConfigError(f"prompt has {len(ids)} tokens; the limit is max_seq_len - 1 = {self.max_seq_len - 1}")
        V = self.hf_config.vocab_size
        if min(ids) < 0 or max(ids) >= V:
            raise ConfigError(f"token ids must be in [0, {V})")
        rid = request_id or f"req-{uuid.uuid4().hex[:16]}"
        return self._frontend.submit(rid, ids, gen)

    def _wait(self, states) -> list:
        try:
            for st in states:
                while not st.done.wait(0.1):
                    pass
        except KeyboardInterrupt:
            for st in states:
                self._frontend.cancel(st.rid)
            raise
        return [st.response() for st in states]

    @staticmethod
    def _configs(config, n: int) -> list:
        if config is None or isinstance(config, GenerationConfig):
            return [config] * n
        cs = list(config)
        if len(cs) != n:
            raise ConfigError(f"got {len(cs)} generation configs for {n} prompts")
        return cs

    def generate(self, prompts, config=None, request_id=None):
        """Generate completions. ``prompts``: a string (returns one Response) or a list of strings (returns a list).

        ``config``: one GenerationConfig for every prompt, or a list with one per prompt.
        ``request_id``: for one prompt, its id; for a list, either a list of ids or a prefix (ids become
        ``<prefix>-<i>``). Ids can be passed to ``cancel`` from another thread while ``generate`` waits.
        All prompts are submitted at once and scheduled with continuous batching.
        """
        single = isinstance(prompts, str)
        plist = [prompts] if single else list(prompts)
        cfgs = self._configs(config, len(plist))
        if request_id is None or single:
            rids = [request_id] * len(plist)
        elif isinstance(request_id, str):
            rids = [f"{request_id}-{i}" for i in range(len(plist))]
        else:
            rids = list(request_id)
            if len(rids) != len(plist):
                raise ConfigError(f"got {len(rids)} request ids for {len(plist)} prompts")
        self._check_usable()
        ids = [self._encode(p) for p in plist]
        states = []
        try:
            for i, c, r in zip(ids, cfgs, rids):
                states.append(self._start(i, c, r))
        except BaseException:
            for st in states:
                self._frontend.cancel(st.rid)
            raise
        out = self._wait(states)
        return out[0] if single else out

    def generate_ids(self, token_ids: Sequence[Sequence[int]], config=None) -> list:
        """Like ``generate`` but takes already tokenized prompts (no special tokens are added)."""
        lists = [list(map(int, t)) for t in token_ids]
        cfgs = self._configs(config, len(lists))
        states = [self._start(i, c) for i, c in zip(lists, cfgs)]
        return self._wait(states)

    def _iter(self, st) -> Iterator[TokenEvent]:
        from .runtime.scheduler import _DONE
        finished = False
        try:
            while True:
                try:
                    ev = st.q.get(timeout=0.1)
                except Exception:  # queue.Empty
                    continue
                if ev is _DONE:
                    finished = True
                    return
                yield ev
        finally:
            if not finished and not self._closed:
                self._frontend.cancel(st.rid)

    def stream(self, prompt: str, config: Optional[GenerationConfig] = None,
               request_id: Optional[str] = None) -> Iterator[TokenEvent]:
        """Submit one prompt and return an iterator of TokenEvents (one per generated token; the last one has
        ``finished=True``). Closing the iterator early cancels the request. A cancelled request ends with an event
        whose token_id is -1 and finish_reason is "cancelled"."""
        st = self._start(self._encode(prompt), config, request_id)
        return self._iter(st)

    def apply_chat_template(self, messages: Sequence[dict]) -> str:
        if not getattr(self.tokenizer, "chat_template", None):
            raise ConfigError(f"the tokenizer of {self.config.model} has no chat template")
        try:
            return self.tokenizer.apply_chat_template(list(messages), add_generation_prompt=True, tokenize=False)
        except Exception as e:
            raise ConfigError(f"cannot apply the chat template: {e}") from e

    def chat(self, messages: Sequence[dict], config: Optional[GenerationConfig] = None,
             request_id: Optional[str] = None) -> Response:
        """Generate the assistant reply for a list of {"role", "content"} messages using the tokenizer chat template."""
        self._check_usable()
        st = self._start(self._encode(self.apply_chat_template(messages), chat=True), config, request_id)
        return self._wait([st])[0]

    def stream_chat(self, messages: Sequence[dict], config: Optional[GenerationConfig] = None,
                    request_id: Optional[str] = None) -> Iterator[TokenEvent]:
        """Streaming version of ``chat``."""
        self._check_usable()
        st = self._start(self._encode(self.apply_chat_template(messages), chat=True), config, request_id)
        return self._iter(st)

    def cancel(self, request_id: str) -> bool:
        """Cancel a running or waiting request. Returns False if it is unknown or already finished."""
        self._check_usable()
        return self._frontend.cancel(request_id)

    def stats(self) -> EngineStats:
        self._check_usable()
        return self._frontend.stats()

    def reset_stats(self) -> None:
        """Zero the counters reported by ``stats()`` (and the CUDA peak memory counter)."""
        self._check_usable()
        self._frontend.reset_stats()

    def set_dispatch(self, policy: str, info: Optional[str] = None, rounds: Optional[int] = None) -> str:
        """Switch the replica dispatch policy on every rank between two scheduler steps (blocks until applied).
        Requests in flight continue; a dispatch policy changes only which replica runs a token. Returns the policy
        now in effect ("auto" resolves to the safe default "primary"). Non-default policies warn as experimental."""
        self._check_usable()
        pol = resolve_dispatch(policy)
        _check_execution(getattr(self, "execution", "ep"), pol)
        if info is not None and info not in DISPATCH_INFO:
            raise ConfigError(f"dispatch_info must be one of {DISPATCH_INFO}")
        if rounds is not None and rounds < 1:
            raise ConfigError("dispatch_rounds must be >= 1")
        if pol != SAFE_DEFAULT_DISPATCH:
            msg = f"dispatch={pol!r} is experimental; the safe default is {SAFE_DEFAULT_DISPATCH!r}"
            warnings.warn(msg, ExperimentalFeatureWarning, stacklevel=2)
            log.warning(msg)
        kw: dict[str, Any] = dict(policy=pol)
        if info is not None:
            kw["info"] = info
        if rounds is not None:
            kw["rounds"] = rounds
        self._frontend.control({"set_policy": kw})
        self.dispatch = pol
        self._frontend.dispatch = pol
        return pol

    def queue_depth(self) -> dict:
        """Requests waiting for a slot and running, overall and per rank."""
        self._check_usable()
        return self._frontend.counts()

    # ------------------------------------------------------------------ profiling
    def set_profiling(self, enabled: bool = True) -> None:
        """Enable per-phase MoE timers (router, dispatch, all-to-all, expert compute, combine) on this rank.
        On CUDA this adds synchronization and slows generation."""
        self.ctx.profile = bool(enabled)

    def profile_report(self) -> dict:
        """Accumulated per-phase MoE milliseconds and forward-pass timings on this rank."""
        b = self._batch
        return dict(moe_phase_ms=dict(b.phase_ms), forward_ms=dict(b.forward_ms), forward_count=dict(b.forward_count))

    # ------------------------------------------------------------------ shutdown
    def close(self) -> None:
        """Rank 0: finish (cancel) outstanding requests and stop every rank. Other ranks: wait until rank 0 closes."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._frontend is not None:
            self._frontend.close()
        if self._worker_thread is not None:
            while self._worker_thread.is_alive():
                self._worker_thread.join(0.5)
        if self.world_size > 1:
            import torch.distributed as dist
            try:
                dist.barrier(group=self._ctrl)
                dist.destroy_process_group(self._ctrl)
                if self._owns_pg:
                    dist.destroy_process_group()
            except Exception:  # best effort at shutdown
                log.warning("process group teardown failed", exc_info=True)
        if self._worker_error is not None:
            raise ExpertFlowError(f"worker loop failed on rank {self.rank}: {self._worker_error!r}")

    def wait(self) -> None:
        """Alias of close() for ranks other than 0: block until rank 0 shuts the engine down."""
        self.close()

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def worker_main(model: Optional[str] = None, **kwargs) -> Optional[Engine]:
    """Entry point for launch scripts: build the engine on this rank. Ranks other than 0 serve collective steps and
    return None once rank 0 closes; rank 0 gets the Engine back.

        engine = worker_main("Qwen/Qwen3-30B-A3B-Instruct-2507")
        if engine is not None:          # rank 0
            print(engine.generate("Hello").text)
            engine.close()
    """
    model = model or os.environ.get("EXPERTFLOW_MODEL")
    if not model:
        raise ConfigError("worker_main needs a model name (argument or EXPERTFLOW_MODEL)")
    engine = Engine.from_pretrained(model, **kwargs)
    if engine.is_main_process:
        return engine
    engine.close()
    return None
