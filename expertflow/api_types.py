"""Public types shared by the Python API, the CLI, the inference server and the benchmark tools.

This module is the contract between workstreams: change it only with care, keep it dependency free.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Iterator, Literal, Optional, Protocol, Sequence

# Dispatch policies. "auto" resolves to the verified safe default ("primary") unless a policy has passed the
# correctness and performance gates for the detected hardware; experimental policies must be requested explicitly.
DispatchPolicy = Literal["auto", "primary", "hash", "round_robin", "local", "greedy", "waterfill"]
PlacementPolicy = Literal["uniform", "prefix", "eplb", "peak"]
SAFE_DEFAULT_DISPATCH: Final = "primary"
SAFE_DEFAULT_PLACEMENT: Final = "uniform"


class ExpertFlowError(Exception):
    """Base class for errors raised by the public API."""


class UnsupportedModelError(ExpertFlowError):
    pass


class UnsupportedHardwareError(ExpertFlowError):
    pass


class ConfigError(ExpertFlowError):
    pass


class EngineClosedError(ExpertFlowError):
    pass


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 128
    temperature: float = 0.0          # 0 means greedy decoding (deterministic)
    top_p: float = 1.0
    top_k: int = 0                    # 0 disables top-k filtering
    stop: Sequence[str] = ()
    seed: Optional[int] = None
    ignore_eos: bool = False          # keep generating past end-of-sequence tokens (benchmarks with fixed lengths)

    def validate(self) -> None:
        if self.max_new_tokens < 1:
            raise ConfigError("max_new_tokens must be >= 1")
        if self.temperature < 0:
            raise ConfigError("temperature must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ConfigError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ConfigError("top_k must be >= 0")


@dataclass(frozen=True)
class ParallelConfig:
    expert_parallel: bool = True
    world_size: Optional[int] = None      # None: from the launcher (torchrun / srun) or 1
    backend: Optional[str] = None         # None: nccl on CUDA, gloo on CPU


@dataclass(frozen=True)
class MoEConfig:
    dispatch: DispatchPolicy = "auto"
    placement: PlacementPolicy = SAFE_DEFAULT_PLACEMENT
    extra_slots: int = 0                  # replica budget: extra expert slots per layer across all ranks
    dispatch_info: Literal["global", "local", "stale"] = "global"
    dispatch_rounds: int = 8
    # Opt-in, experimental: fixed-capacity MoE execution without count exchange or host sync per layer
    # (docs/engine-fixedcap.md). Needs a count-free dispatch ("primary", "hash", "round_robin", "local",
    # "lookup", "whole_uniform"); steps with more than fixedcap_max_tokens rows per rank use the default path.
    execution: Literal["ep", "fixedcap"] = "ep"
    fixedcap_max_tokens: int = 64
    fixedcap_compute: Literal["dense", "fold", "grouped"] = "dense"
    fixedcap_graph: bool = False          # CUDA only: replay each fixedcap layer call from a CUDA graph


@dataclass(frozen=True)
class EngineConfig:
    model: str
    revision: Optional[str] = None
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    max_batch_size: int = 16
    max_seq_len: int = 4096
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    trust_remote_code: bool = False


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Response:
    request_id: str
    text: str
    token_ids: list[int]
    finish_reason: Literal["stop", "length", "cancelled", "error"]
    usage: Usage
    ttft_s: Optional[float] = None
    latency_s: Optional[float] = None


@dataclass
class TokenEvent:
    """One streamed event. Token events have ``token_id >= 0``; the last token event of a request that ends with
    "stop" or "length" has ``finished=True``. When a request ends without a token to attach the end to (cancelled,
    error), the stream ends with a non-token event: ``token_id == -1``, ``text == ""``, ``finished=True`` and
    ``finish_reason`` set."""
    request_id: str
    token_id: int
    text: str                    # incremental decoded text for this token (may be empty for partial characters)
    index: int                   # 0-based position in the completion
    finished: bool = False
    finish_reason: Optional[str] = None


@dataclass
class EngineStats:
    requests_completed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    uptime_s: float = 0.0
    mean_ttft_s: Optional[float] = None
    mean_itl_s: Optional[float] = None
    tokens_per_s: Optional[float] = None
    world_size: int = 1
    dispatch: str = SAFE_DEFAULT_DISPATCH
    placement: str = SAFE_DEFAULT_PLACEMENT
    moe_imbalance_mean: Optional[float] = None   # max/mean rank load per layer step, when measured
    gpu_memory_bytes: Optional[int] = None
    dispatch_bytes: Optional[int] = None         # token activation bytes sent to other ranks (all ranks summed)
    combine_bytes: Optional[int] = None          # expert output bytes returned to other ranks (all ranks summed)
    remote_fraction: Optional[float] = None      # share of (token, expert) assignments computed on another rank


class EngineProtocol(Protocol):
    """Methods the server and benchmark tools rely on. expertflow.api.Engine implements this."""

    config: EngineConfig

    def generate(self, prompts: str | Sequence[str], config: Optional[GenerationConfig] = None) -> Response | list[Response]: ...

    def stream(self, prompt: str, config: Optional[GenerationConfig] = None,
               request_id: Optional[str] = None) -> Iterator[TokenEvent]: ...

    def chat(self, messages: Sequence[dict], config: Optional[GenerationConfig] = None) -> Response: ...

    def cancel(self, request_id: str) -> bool: ...

    def stats(self) -> EngineStats: ...

    def close(self) -> None: ...
