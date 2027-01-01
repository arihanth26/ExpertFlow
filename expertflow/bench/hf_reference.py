"""Stock Hugging Face reference engine: ``transformers`` ``generate`` behind the ExpertFlow HTTP server.

This is the "no serving engine" baseline. The model is loaded with ``AutoModelForCausalLM.from_pretrained`` and every
request runs one ``model.generate`` call (batch size 1, the stock Transformers MoE implementation, no continuous
batching, no expert parallelism). It reuses ``expertflow.server`` for HTTP, so the API layer is identical to the one
ExpertFlow is measured with and the difference between the two isolates the model executor and scheduler.

The engine is not thread safe: the server must run it with ``max_concurrency=1`` (the default), so concurrent client
requests queue in the server and that wait counts toward their TTFT.

    python -m expertflow.bench.hf_reference --model /path/to/model --dtype bfloat16 --device cuda --port 0

``--port 0`` binds a free port chosen by the operating system and prints it (``listening port N``), and writes it to
``--port-file`` when given.
"""
from __future__ import annotations

import argparse
import copy
import logging
import queue
import socket
import sys
import threading
import time
import uuid
from typing import Iterator, Optional, Sequence

from ..api_types import (ConfigError, EngineClosedError, EngineConfig, EngineStats, GenerationConfig, Response,
                         TokenEvent, Usage)
from ..runtime.text import TextTracker

log = logging.getLogger("expertflow.bench.hf_reference")
_DONE = object()


class HFReferenceEngine:
    """EngineProtocol over ``transformers`` ``generate``; one request at a time."""

    thread_safe = False

    def __init__(self, model: str, dtype: str = "bfloat16", device: str = "cuda", max_seq_len: int = 4096,
                 revision: Optional[str] = None, trust_remote_code: bool = False, attn_implementation: Optional[str] = None,
                 _model=None, _tokenizer=None):
        import torch  # noqa: PLC0415
        self.config = EngineConfig(model=model, revision=revision, dtype=dtype, device=device, max_batch_size=1,
                                   max_seq_len=max_seq_len, trust_remote_code=trust_remote_code)
        self._torch = torch
        self._closed = False
        self._lock = threading.Lock()
        self._cancel: dict = {}
        self._stats = dict(n=0, p=0, c=0, t0=time.monotonic())
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32,
              "auto": torch.bfloat16 if self.device.type == "cuda" else torch.float32}[dtype]
        if _model is not None:
            self.model, self.tokenizer = _model, _tokenizer
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
            kw = dict(revision=revision, trust_remote_code=trust_remote_code, dtype=td)
            if attn_implementation:
                kw["attn_implementation"] = attn_implementation
            if self.device.type == "cuda":
                kw["device_map"] = {"": self.device.index if self.device.index is not None else 0}
            t = time.monotonic()
            self.model = AutoModelForCausalLM.from_pretrained(model, **kw)
            if self.device.type != "cuda":
                self.model.to(self.device)
            self.load_s = time.monotonic() - t
            from pathlib import Path  # noqa: PLC0415

            from .. import demo_model  # noqa: PLC0415
            if (Path(model) / "EXPERTFLOW_DEMO").exists():   # the built-in tiny test checkpoint
                self.tokenizer = demo_model.load_tokenizer(model)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision,
                                                               trust_remote_code=trust_remote_code)
        self.model.eval()
        self.dtype = td
        mpe = getattr(self.model.config, "max_position_embeddings", None) or max_seq_len
        self.max_seq_len = min(max_seq_len, int(mpe))

    # ------------------------------------------------------------------ tokenization (same rules as expertflow.api)
    def _encode(self, prompt: str, chat: bool = False) -> list:
        if not isinstance(prompt, str):
            raise ConfigError("prompt must be a string")
        bos = getattr(self.tokenizer, "bos_token", None)
        if bos and prompt.startswith(bos):
            chat = True
        return list(self.tokenizer(prompt, add_special_tokens=not chat)["input_ids"])

    def count_tokens(self, text: str) -> int:
        return len(self._encode(text))

    def apply_chat_template(self, messages: Sequence[dict]) -> str:
        if not getattr(self.tokenizer, "chat_template", None):
            raise ConfigError(f"the tokenizer of {self.config.model} has no chat template")
        return self.tokenizer.apply_chat_template(list(messages), add_generation_prompt=True, tokenize=False)

    # ------------------------------------------------------------------ generation
    def _gen_config(self, cfg: GenerationConfig) -> tuple:
        """(generation_config, overrides). The base config is a copy of the checkpoint's, so Transformers' merge of
        model defaults into a user config changes nothing; the overrides are applied after that merge, so the
        request's settings (and only those) decide sampling. Checkpoint sampling defaults such as Qwen's
        temperature 0.7 / top_p 0.8 / top_k 20 therefore do not leak in, matching vLLM's --generation-config vllm."""
        gc = copy.deepcopy(self.model.generation_config)
        greedy = cfg.temperature == 0
        kw = dict(max_new_tokens=int(cfg.max_new_tokens), min_new_tokens=None, do_sample=not greedy,
                  temperature=1.0 if greedy else float(cfg.temperature), top_p=1.0 if greedy else float(cfg.top_p),
                  top_k=None if greedy or not cfg.top_k else int(cfg.top_k))
        for k in ("repetition_penalty", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff"):
            if getattr(gc, k, None) is not None:
                kw[k] = 1.0 if k in ("repetition_penalty", "typical_p") else None
        pad = gc.pad_token_id
        if pad is None:
            pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else (
                self.tokenizer.eos_token_id or 0)
        kw["pad_token_id"] = pad
        if cfg.ignore_eos:
            kw["eos_token_id"] = None   # no end-of-sequence stopping criterion: generate exactly max_new_tokens
        return gc, kw

    def stream(self, prompt: str, config: Optional[GenerationConfig] = None,
               request_id: Optional[str] = None) -> Iterator[TokenEvent]:
        cfg = config or GenerationConfig()
        cfg.validate()
        if self._closed:
            raise EngineClosedError("engine is closed")
        ids = self._encode(prompt)
        if not ids:
            raise ConfigError("prompt is empty after tokenization")
        if len(ids) + cfg.max_new_tokens > self.max_seq_len:
            raise ConfigError(f"prompt ({len(ids)} tokens) plus max_tokens exceeds max_seq_len={self.max_seq_len}")
        rid = request_id or f"hf-{uuid.uuid4().hex[:16]}"
        return self._stream(ids, cfg, rid)

    def _stream(self, ids: list, cfg: GenerationConfig, rid: str) -> Iterator[TokenEvent]:
        torch = self._torch
        from transformers import StoppingCriteria, StoppingCriteriaList  # noqa: PLC0415
        from transformers.generation.streamers import BaseStreamer  # noqa: PLC0415
        q: queue.Queue = queue.Queue()
        cancel = threading.Event()
        with self._lock:
            self._cancel[rid] = cancel

        class _Streamer(BaseStreamer):
            first = True

            def put(self, value):
                if self.first:          # generate passes the prompt first
                    self.first = False
                    return
                for t in value.reshape(-1).tolist():
                    q.put(int(t))

            def end(self):
                q.put(_DONE)

        class _Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return torch.full((input_ids.shape[0],), cancel.is_set(), dtype=torch.bool, device=input_ids.device)

        gc, overrides = self._gen_config(cfg)
        err: list = []

        def work():
            try:
                if cfg.seed is not None:
                    torch.manual_seed(int(cfg.seed))
                x = torch.tensor([ids], dtype=torch.long, device=self.device)
                with torch.inference_mode():
                    self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=gc,
                                        streamer=_Streamer(), stopping_criteria=StoppingCriteriaList([_Cancel()]),
                                        **overrides)
            except BaseException as e:  # noqa: BLE001 (surfaced to the caller below)
                err.append(e)
                q.put(_DONE)

        th = threading.Thread(target=work, name=f"hf-generate-{rid}", daemon=True)
        th.start()
        tracker = TextTracker(self.tokenizer)
        eos = set()
        e = getattr(gc, "eos_token_id", None)
        if e is not None:
            eos = set(e if isinstance(e, (list, tuple)) else [e])
        n, finished = 0, False
        try:
            # every token is yielded as soon as generate produces it (no look-ahead, which would delay each token
            # by one decode step); the last one is marked finished when that is known at that point (budget
            # reached or an end-of-sequence token), otherwise a closing non-token event carries the finish reason
            while True:
                tok = q.get()
                if tok is _DONE:
                    break
                n += 1
                delta, _ = tracker.add(tok)
                known_last = n >= cfg.max_new_tokens or (not cfg.ignore_eos and tok in eos)
                if known_last:
                    delta += tracker.flush()
                    finished = True
                    yield TokenEvent(rid, tok, delta, n - 1, True, "length" if n >= cfg.max_new_tokens else "stop")
                    break
                yield TokenEvent(rid, tok, delta, n - 1)
            if not finished:
                th.join()
                if err:
                    raise err[0]
                if cfg.ignore_eos and not cancel.is_set():
                    raise RuntimeError(f"ignore_eos was not honored: {n} of {cfg.max_new_tokens} tokens")
                yield TokenEvent(rid, -1, tracker.flush(), n, True, "cancelled" if cancel.is_set() else "stop")
        finally:
            cancel.set()
            th.join()
            with self._lock:
                self._cancel.pop(rid, None)
                self._stats["n"] += 1
                self._stats["p"] += len(ids)
                self._stats["c"] += n

    def generate(self, prompts, config: Optional[GenerationConfig] = None, request_id: Optional[str] = None):
        single = isinstance(prompts, str)
        out = []
        for i, p in enumerate([prompts] if single else list(prompts)):
            rid = request_id if single and request_id else f"hf-{uuid.uuid4().hex[:16]}"
            t0 = time.monotonic()
            ttft = None
            toks, text, finish = [], [], "stop"
            for ev in self.stream(p, config, rid):
                if ev.token_id >= 0:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    toks.append(ev.token_id)
                text.append(ev.text)
                if ev.finished:
                    finish = ev.finish_reason or "stop"
            out.append(Response(rid, "".join(text), toks, finish, Usage(self.count_tokens(p), len(toks)), ttft,
                                time.monotonic() - t0))
        return out[0] if single else out

    def chat(self, messages: Sequence[dict], config: Optional[GenerationConfig] = None,
             request_id: Optional[str] = None) -> Response:
        return self.generate(self.apply_chat_template(messages), config, request_id)

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            ev = self._cancel.get(request_id)
        if ev is None:
            return False
        ev.set()
        return True

    def stats(self) -> EngineStats:
        s = self._stats
        mem = None
        if self.device.type == "cuda":
            try:
                mem = int(self._torch.cuda.max_memory_allocated(self.device))
            except Exception:  # noqa: BLE001
                mem = None
        return EngineStats(requests_completed=s["n"], prompt_tokens=s["p"], completion_tokens=s["c"],
                           uptime_s=time.monotonic() - s["t0"], world_size=1, dispatch="stock-transformers",
                           placement="none", gpu_memory_bytes=mem)

    def close(self) -> None:
        self._closed = True
        for ev in list(self._cancel.values()):
            ev.set()


def _free_socket(host: str, port: int) -> socket.socket:
    s = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host.strip("[]"), port))
    s.listen(2048)
    return s


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m expertflow.bench.hf_reference", description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="Hugging Face model id or local path")
    p.add_argument("--revision")
    p.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu"])
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--attn-implementation", default=None, help="passed to from_pretrained (default: Transformers)")
    p.add_argument("--served-model-name", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0, help="0 = a free port chosen by the operating system")
    p.add_argument("--port-file", default=None, help="write the bound port to this file")
    p.add_argument("--max-queue", type=int, default=512)
    p.add_argument("--request-timeout", type=float, default=3600.0)
    p.add_argument("--log-level", default="info")
    a = p.parse_args(argv)
    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn  # noqa: PLC0415

    from ..server.app import create_app  # noqa: PLC0415
    from ..server.settings import ServerSettings  # noqa: PLC0415
    settings = ServerSettings(host=a.host, port=a.port, max_concurrency=1, max_queue=a.max_queue,
                              request_timeout_s=a.request_timeout, model_name=a.served_model_name or a.model).resolve()
    settings.check_bind()
    sock = _free_socket(a.host, a.port)
    port = sock.getsockname()[1]
    if a.port_file:
        with open(a.port_file, "w", encoding="utf-8") as f:
            f.write(f"{port}\n")
    print(f"listening port {port}", flush=True)

    def factory():
        return HFReferenceEngine(a.model, a.dtype, a.device, a.max_seq_len, a.revision,
                                 attn_implementation=a.attn_implementation)

    app = create_app(factory, settings)
    uvicorn.Server(uvicorn.Config(app, log_level=a.log_level, access_log=False)).run(sockets=[sock])
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
