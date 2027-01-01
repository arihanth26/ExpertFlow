"""Request schemas for the supported OpenAI API subset, with explicit rejection of everything else.

Order of checks for a request body:
1. The body must be a JSON object.
2. Known-but-unsupported OpenAI parameters are accepted only at their neutral value (for example ``n=1`` or
   ``presence_penalty=0``); any other value is rejected with 400 ``unsupported_parameter`` naming the parameter.
3. Unrecognized parameters are rejected with 400 ``unknown_parameter``.
4. Pydantic validates types and ranges; the first failure is reported as 400 ``invalid_value`` with ``param``.
"""
from __future__ import annotations

from typing import Any, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..api_types import GenerationConfig
from .errors import invalid, unknown, unsupported

MAX_STOP = 4


def _neutral(*values):
    # compare with type so that 0 does not count as False (legacy completions logprobs=0 is a real request)
    return lambda v: any(v is x if x is None else (type(v) is type(x) and v == x) for x in values)


# parameter -> predicate that is True when the value is neutral (has no effect), so it can be accepted
_UNSUPPORTED_COMMON = {
    "n": _neutral(None, 1),
    "presence_penalty": _neutral(None, 0, 0.0),
    "frequency_penalty": _neutral(None, 0, 0.0),
    "logit_bias": lambda v: v is None or v == {},
    "logprobs": _neutral(None, False),
    "top_logprobs": _neutral(None),
    "service_tier": _neutral(None, "auto", "default"),
}
UNSUPPORTED_COMPLETIONS = dict(_UNSUPPORTED_COMMON, **{
    "echo": _neutral(None, False),
    "best_of": _neutral(None, 1),
    "suffix": _neutral(None, ""),
})
UNSUPPORTED_CHAT = dict(_UNSUPPORTED_COMMON, **{
    "tools": lambda v: v is None or v == [],
    "tool_choice": _neutral(None, "none"),
    "parallel_tool_calls": _neutral(None),
    "functions": lambda v: v is None or v == [],
    "function_call": _neutral(None, "none"),
    "response_format": lambda v: v is None or v == {"type": "text"},
    "modalities": lambda v: v is None or v == ["text"],
    "audio": _neutral(None),
    "prediction": _neutral(None),
    "reasoning_effort": _neutral(None),
    "store": _neutral(None, False),
    "metadata": lambda v: v is None or v == {},
    "web_search_options": _neutral(None),
})


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_usage: bool = False


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    temperature: Optional[float] = Field(None, ge=0, le=2)
    top_p: Optional[float] = Field(None, gt=0, le=1)
    top_k: Optional[int] = Field(None, ge=0)           # ExpertFlow extension (not in the OpenAI API)
    ignore_eos: Optional[bool] = None                   # extension (also in vLLM and SGLang): generate to max_tokens
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    user: Optional[str] = None                          # accepted for compatibility; not used


class CompletionRequest(_Base):
    prompt: Union[str, List[str]]
    max_tokens: Optional[int] = Field(None, ge=1)


class TextPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["text"]
    text: str


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "developer", "user", "assistant"]
    content: Union[str, List[TextPart]]
    name: Optional[str] = None

    def plain(self) -> dict:
        c = self.content if isinstance(self.content, str) else "".join(p.text for p in self.content)
        d = {"role": self.role, "content": c}
        if self.name:
            d["name"] = self.name
        return d


class ChatRequest(_Base):
    messages: List[ChatMessage] = Field(..., min_length=1)
    max_tokens: Optional[int] = Field(None, ge=1)
    max_completion_tokens: Optional[int] = Field(None, ge=1)


def _precheck(body: Any, table: dict, fields: set) -> dict:
    if not isinstance(body, dict):
        raise invalid("request body must be a JSON object", None, "invalid_body")
    body = dict(body)
    for k in list(body):
        if k in table:
            if not table[k](body[k]):
                raise unsupported(k, f"only the neutral value is accepted (got {body[k]!r})")
            body.pop(k)
        elif k not in fields:
            raise unknown(k)
    so = body.get("stream_options")
    if so is not None and not body.get("stream"):
        raise invalid("stream_options is only allowed when stream is true", "stream_options")
    return body


def _is_type_tag(x) -> bool:
    # pydantic adds union member tags such as 'str', 'list[str]' or 'TextPart' to error locations
    if isinstance(x, int):
        return False
    x = str(x)
    return x in ("str", "int", "float", "bool") or "[" in x or x[:1].isupper()


def _validate(model, body):
    try:
        return model.model_validate(body)
    except ValidationError as e:
        err = e.errors()[0]
        loc = ".".join(str(x) for x in err.get("loc", ()) if not _is_type_tag(x))
        raise invalid(f"{loc or 'body'}: {err.get('msg', 'invalid value')}", loc or None) from None


def _check_stop(stop) -> tuple:
    if stop is None:
        return ()
    stops = [stop] if isinstance(stop, str) else list(stop)
    if len(stops) > MAX_STOP:
        raise invalid(f"at most {MAX_STOP} stop sequences are allowed", "stop")
    if any(s == "" for s in stops):
        raise invalid("stop sequences must be non-empty", "stop")
    return tuple(stops)


def parse_completion(body: Any) -> CompletionRequest:
    raw = body if isinstance(body, dict) else None
    if raw is not None and isinstance(raw.get("prompt"), list) and raw["prompt"] and not all(
            isinstance(p, str) for p in raw["prompt"]):
        raise unsupported("prompt", "token id arrays are not supported; send text or a list of strings")
    body = _precheck(body, UNSUPPORTED_COMPLETIONS, set(CompletionRequest.model_fields))
    req = _validate(CompletionRequest, body)
    if isinstance(req.prompt, list) and not req.prompt:
        raise invalid("prompt list must not be empty", "prompt")
    _check_stop(req.stop)
    return req


def parse_chat(body: Any) -> ChatRequest:
    if isinstance(body, dict) and isinstance(body.get("messages"), list):
        for i, m in enumerate(body["messages"]):
            if not isinstance(m, dict):
                continue
            if m.get("role") in ("tool", "function"):
                raise unsupported(f"messages[{i}].role", f"role '{m['role']}' (tool calling) is not supported")
            for k in ("tool_calls", "function_call", "audio", "refusal"):
                if m.get(k) is not None:
                    raise unsupported(f"messages[{i}].{k}")
            c = m.get("content")
            if isinstance(c, list):
                for j, p in enumerate(c):
                    if isinstance(p, dict) and p.get("type") not in (None, "text"):
                        raise unsupported(f"messages[{i}].content[{j}].type",
                                          f"content part type '{p.get('type')}' is not supported; only 'text'")
    body = _precheck(body, UNSUPPORTED_CHAT, set(ChatRequest.model_fields))
    req = _validate(ChatRequest, body)
    if req.max_tokens is not None and req.max_completion_tokens is not None:
        raise invalid("set either max_tokens or max_completion_tokens, not both", "max_completion_tokens")
    _check_stop(req.stop)
    return req


def generation_config(req: Union[CompletionRequest, ChatRequest], default_max_tokens: int,
                      max_seq_len: Optional[int]) -> GenerationConfig:
    """Map request fields to GenerationConfig. Omitted temperature and top_p default to 1.0 as in the OpenAI API."""
    mt = req.max_tokens
    param = "max_tokens"
    if isinstance(req, ChatRequest) and req.max_completion_tokens is not None:
        mt, param = req.max_completion_tokens, "max_completion_tokens"
    if mt is None:
        mt = default_max_tokens if not max_seq_len else min(default_max_tokens, max_seq_len)
    if max_seq_len and mt > max_seq_len:
        raise invalid(f"{param}={mt} exceeds the engine max_seq_len={max_seq_len}", param)
    cfg = GenerationConfig(max_new_tokens=int(mt),
                           temperature=1.0 if req.temperature is None else float(req.temperature),
                           top_p=1.0 if req.top_p is None else float(req.top_p),
                           top_k=0 if req.top_k is None else int(req.top_k),
                           stop=_check_stop(req.stop), seed=req.seed, ignore_eos=bool(req.ignore_eos))
    try:
        cfg.validate()
    except Exception as e:  # noqa: BLE001 (ConfigError)
        raise invalid(str(e)) from None
    return cfg
