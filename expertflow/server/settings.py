"""Server settings."""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from typing import Optional

from ..api_types import ConfigError


def is_loopback(host: str) -> bool:
    if host in ("localhost", "ip6-localhost"):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


@dataclass
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: Optional[str] = None            # bearer token; None disables auth (loopback only unless insecure_no_auth)
    insecure_no_auth: bool = False           # explicit opt-out of auth on a non-loopback bind
    model_name: Optional[str] = None         # name served by /v1/models; default engine.config.model
    max_concurrency: int = 1                 # engine requests running at once (1 unless the engine is thread safe)
    max_queue: int = 64                      # requests waiting for a slot; beyond this: 429 + Retry-After
    request_timeout_s: float = 600.0         # per request, from arrival to last token (504 when exceeded)
    drain_timeout_s: float = 30.0            # graceful shutdown: wait this long for in-flight requests
    default_max_tokens: int = 256            # when the request omits max_tokens
    max_prompts_per_request: int = 64        # list prompts in /v1/completions
    max_body_bytes: int = 8 * 1024 * 1024    # larger request bodies get 413
    retry_after_s: int = 1                   # Retry-After value on 429
    metrics_require_auth: bool = True        # /metrics behind the bearer token when api_key is set
    close_engine_on_shutdown: bool = True

    def resolve(self) -> "ServerSettings":
        """Apply the EXPERTFLOW_API_KEY environment variable and validate. Returns self."""
        if self.api_key is None and os.environ.get("EXPERTFLOW_API_KEY"):
            self.api_key = os.environ["EXPERTFLOW_API_KEY"]
        if self.api_key is not None and not self.api_key.strip():
            raise ConfigError("api_key must not be empty")
        if self.max_concurrency < 1:
            raise ConfigError("max_concurrency must be >= 1")
        if self.max_queue < 0:
            raise ConfigError("max_queue must be >= 0")
        if self.request_timeout_s <= 0 or self.drain_timeout_s < 0:
            raise ConfigError("timeouts must be positive")
        return self

    def check_bind(self) -> None:
        """Refuse an unauthenticated server on a non-loopback interface unless explicitly allowed."""
        if not is_loopback(self.host) and not self.api_key and not self.insecure_no_auth:
            raise ConfigError(
                f"binding to {self.host!r} (not loopback) requires an API key: pass --api-key or set "
                "EXPERTFLOW_API_KEY, or pass --insecure-no-auth to accept an unauthenticated network-facing server")
