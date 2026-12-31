"""OpenAI-style structured errors: ``{"error": {"message", "type", "param", "code"}}``."""
from __future__ import annotations

from typing import Optional


class APIError(Exception):
    def __init__(self, status: int, message: str, type: str = "invalid_request_error", param: Optional[str] = None,
                 code: Optional[str] = None, headers: Optional[dict] = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type
        self.param = param
        self.code = code
        self.headers = headers or {}

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.type, "param": self.param, "code": self.code}}


def invalid(message: str, param: Optional[str] = None, code: str = "invalid_value") -> APIError:
    return APIError(400, message, "invalid_request_error", param, code)


def unsupported(param: str, detail: str = "") -> APIError:
    msg = f"parameter '{param}' is not supported by this server"
    return APIError(400, msg + (f": {detail}" if detail else ""), "invalid_request_error", param,
                    "unsupported_parameter")


def unknown(param: str) -> APIError:
    return APIError(400, f"unrecognized request argument: '{param}'", "invalid_request_error", param,
                    "unknown_parameter")


def auth_error() -> APIError:
    return APIError(401, "missing or invalid API key (send 'Authorization: Bearer <key>')", "authentication_error",
                    None, "invalid_api_key", headers={"WWW-Authenticate": "Bearer"})


def model_not_found(name: str) -> APIError:
    return APIError(404, f"the model '{name}' does not exist on this server", "invalid_request_error", "model",
                    "model_not_found")


def queue_full(retry_after: int) -> APIError:
    return APIError(429, "server is at capacity (request queue full); retry later", "rate_limit_error", None,
                    "queue_full", headers={"Retry-After": str(retry_after)})


def timeout_error(seconds: float) -> APIError:
    return APIError(504, f"request exceeded the server timeout of {seconds:g} s", "timeout_error", None,
                    "request_timeout")


def unavailable(message: str, code: str = "unavailable") -> APIError:
    return APIError(503, message, "server_error", None, code, headers={"Retry-After": "5"})


def internal(message: str = "internal engine error") -> APIError:
    return APIError(500, message, "server_error", None, "engine_error")
