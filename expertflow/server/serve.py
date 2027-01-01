"""``serve()`` and the ``python -m expertflow.server`` command line."""
from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
from typing import Any, Optional, Sequence

from ..api_types import ConfigError, EngineConfig, MoEConfig
from .settings import ServerSettings, is_loopback

log = logging.getLogger("expertflow.server")


def engine_factory(config: EngineConfig):
    """Zero-argument factory that builds ``expertflow.api.Engine`` from ``config`` (imported lazily)."""
    def make():
        from .. import api  # noqa: PLC0415 (heavy import, only when serving a real model)
        cls = api.Engine
        if hasattr(cls, "from_config"):
            return cls.from_config(config)
        return cls(config)
    return make


def _as_engine_or_factory(obj: Any):
    if hasattr(obj, "stream") and hasattr(obj, "generate"):
        return obj, None
    if isinstance(obj, str):
        obj = EngineConfig(model=obj)
    if isinstance(obj, dict):
        obj = EngineConfig(**obj)
    if isinstance(obj, EngineConfig):
        return engine_factory(obj), obj.model
    if callable(obj):
        return obj, None
    raise ConfigError(f"cannot serve {type(obj).__name__}: pass an engine, an EngineConfig or a model id")


def serve(engine_config_or_engine: Any, host: str = "127.0.0.1", port: int = 8000, api_key: Optional[str] = None,
          max_concurrency: int = 1, request_timeout_s: float = 600.0, max_queue: int = 64,
          insecure_no_auth: bool = False, drain_timeout_s: float = 30.0, model_name: Optional[str] = None,
          log_level: str = "info", port_file: Optional[str] = None, **settings_kw) -> None:
    """Serve an engine over HTTP (blocking). Binds 127.0.0.1 by default.

    ``port=0`` lets the operating system choose a free port; the bound port is logged and, with ``port_file``,
    written to that file before the engine starts loading (so a launcher can poll ``/ready`` without a port race).

    A non-loopback ``host`` requires ``api_key`` (or ``EXPERTFLOW_API_KEY``) unless ``insecure_no_auth=True``.
    ``engine_config_or_engine`` may be an engine object, an ``EngineConfig``, a dict of EngineConfig fields, a model
    id string or a zero-argument factory. Config, dict and string forms load the engine in the background after the
    server starts; ``/ready`` reports when it is loaded.
    """
    import uvicorn  # noqa: PLC0415

    from .app import create_app  # noqa: PLC0415

    target, cfg_model = _as_engine_or_factory(engine_config_or_engine)
    settings = ServerSettings(host=host, port=port, api_key=api_key, insecure_no_auth=insecure_no_auth,
                              max_concurrency=max_concurrency, request_timeout_s=request_timeout_s,
                              max_queue=max_queue, drain_timeout_s=drain_timeout_s,
                              model_name=model_name or cfg_model, **settings_kw).resolve()
    settings.check_bind()
    if not is_loopback(host) and not settings.api_key:
        log.warning("serving WITHOUT authentication on %s (--insecure-no-auth)", host)
    app = create_app(target, settings)
    if port == 0 or port_file:
        import socket  # noqa: PLC0415
        sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host.strip("[]"), port))
        sock.listen(2048)
        bound = sock.getsockname()[1]
        log.info("listening on %s port %d", host, bound)
        if port_file:
            with open(port_file, "w", encoding="utf-8") as f:
                f.write(f"{bound}\n")
        cfg = uvicorn.Config(app, log_level=log_level, timeout_graceful_shutdown=int(drain_timeout_s) or None,
                             access_log=False)
        uvicorn.Server(cfg).run(sockets=[sock])
        return
    uvicorn.run(app, host=host, port=port, log_level=log_level, timeout_graceful_shutdown=int(drain_timeout_s) or None,
                access_log=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m expertflow.server",
                                description="Serve an ExpertFlow engine over an OpenAI-compatible API subset.")
    m = p.add_argument_group("model")
    m.add_argument("--model", help="Hugging Face model id or local path")
    m.add_argument("--revision")
    m.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    m.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    m.add_argument("--dispatch", default="auto",
                   choices=["auto", "primary", "hash", "round_robin", "local", "greedy", "waterfill"])
    m.add_argument("--placement", default="uniform", choices=["uniform", "prefix", "eplb", "peak"])
    m.add_argument("--max-batch-size", type=int, default=16)
    m.add_argument("--max-seq-len", type=int, default=4096)
    m.add_argument("--trust-remote-code", action="store_true")
    m.add_argument("--fake", action="store_true", help="serve the deterministic FakeEngine (no model, for testing)")
    m.add_argument("--fake-token-delay", type=float, default=0.01, help="FakeEngine seconds per token")
    s = p.add_argument_group("server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000, help="0 = a free port chosen by the operating system")
    s.add_argument("--port-file", help="write the bound port to this file once the socket is bound")
    s.add_argument("--api-key-file", help="file containing the bearer token (preferred over --api-key)")
    s.add_argument("--api-key", help="bearer token (visible in the process list; prefer EXPERTFLOW_API_KEY)")
    s.add_argument("--insecure-no-auth", action="store_true",
                   help="allow an unauthenticated server on a non-loopback interface")
    s.add_argument("--served-model-name", help="model name reported by /v1/models (default: --model)")
    s.add_argument("--max-concurrency", type=int, default=1,
                   help="engine requests running at once (raise only for a thread-safe engine)")
    s.add_argument("--max-queue", type=int, default=64, help="waiting requests before 429")
    s.add_argument("--request-timeout", type=float, default=600.0, help="seconds per request (504 after)")
    s.add_argument("--drain-timeout", type=float, default=30.0, help="graceful shutdown wait in seconds")
    s.add_argument("--default-max-tokens", type=int, default=256)
    s.add_argument("--log-level", default="info")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    key = a.api_key
    if a.api_key_file:
        with open(a.api_key_file, encoding="utf-8") as f:
            key = f.read().strip()
    if a.fake:
        from .fake_engine import FAKE_MODEL, FakeEngine  # noqa: PLC0415
        target: Any = FakeEngine(EngineConfig(model=FAKE_MODEL, device="cpu",
                                              max_seq_len=a.max_seq_len, moe=MoEConfig(dispatch=a.dispatch)),
                                 token_delay_s=a.fake_token_delay)
    elif a.model:
        target = EngineConfig(model=a.model, revision=a.revision, dtype=a.dtype, device=a.device,
                              max_batch_size=a.max_batch_size, max_seq_len=a.max_seq_len,
                              trust_remote_code=a.trust_remote_code,
                              moe=dataclasses.replace(MoEConfig(), dispatch=a.dispatch, placement=a.placement))
    else:
        print("error: pass --model <id> or --fake", file=sys.stderr)
        return 2
    try:
        serve(target, host=a.host, port=a.port, api_key=key, insecure_no_auth=a.insecure_no_auth,
              max_concurrency=a.max_concurrency, max_queue=a.max_queue, request_timeout_s=a.request_timeout,
              drain_timeout_s=a.drain_timeout, model_name=a.served_model_name, log_level=a.log_level,
              default_max_tokens=a.default_max_tokens, port_file=a.port_file)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
