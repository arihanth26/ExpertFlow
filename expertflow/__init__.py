"""ExpertFlow: an open-source distributed inference engine for Mixture-of-Experts language models.

Public API (imported lazily so that ``import expertflow`` does not load torch):

    from expertflow import Engine, GenerationConfig
"""
from __future__ import annotations

try:
    from ._version import __version__  # written by the packaging workstream
except Exception:  # noqa: missing or broken version file
    __version__ = "0.1.0.dev0"

from .api_types import (SAFE_DEFAULT_DISPATCH, SAFE_DEFAULT_PLACEMENT, ConfigError, EngineClosedError, EngineConfig,
                        EngineProtocol, EngineStats, ExpertFlowError, GenerationConfig, MoEConfig, ParallelConfig,
                        Response, TokenEvent, UnsupportedHardwareError, UnsupportedModelError, Usage)

_LAZY = {
    "Engine": ("expertflow.api", "Engine"),
    "ExperimentalFeatureWarning": ("expertflow.api", "ExperimentalFeatureWarning"),
    "worker_main": ("expertflow.api", "worker_main"),
    "DEMO_MODEL": ("expertflow.demo_model", "DEMO_MODEL"),
}

__all__ = [
    "__version__", "Engine", "ExperimentalFeatureWarning", "worker_main", "DEMO_MODEL",
    "EngineConfig", "GenerationConfig", "MoEConfig", "ParallelConfig", "Response", "TokenEvent", "EngineStats", "Usage",
    "EngineProtocol", "ExpertFlowError", "ConfigError", "UnsupportedModelError", "UnsupportedHardwareError",
    "EngineClosedError", "SAFE_DEFAULT_DISPATCH", "SAFE_DEFAULT_PLACEMENT",
]


def __getattr__(name):
    if name in _LAZY:
        import importlib
        mod, attr = _LAZY[name]
        value = getattr(importlib.import_module(mod), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'expertflow' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
