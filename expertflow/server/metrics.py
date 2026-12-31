"""Prometheus metrics for the inference server.

Uses ``prometheus_client`` (with a private registry per server, so several apps can coexist in one process) when it is
installed, otherwise a small built-in implementation of the Prometheus text exposition format 0.0.4. Engine statistics
(``EngineStats``) are exported as gauges sampled at scrape time; a gauge whose value the engine does not report
(``None``) is exported as NaN (unknown), never as zero.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Callable, Optional, Sequence

try:  # pragma: no cover - exercised implicitly
    import prometheus_client as _pc
    from prometheus_client import CollectorRegistry
    HAVE_PROMETHEUS_CLIENT = True
except ImportError:  # pragma: no cover
    _pc = None
    HAVE_PROMETHEUS_CLIENT = False

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
                   300.0)
ITL_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5)


# ------------------------------------------------------------------------------------------------ built-in fallback
def _fmt(v: float) -> str:
    if v == math.inf:
        return "+Inf"
    if v == -math.inf:
        return "-Inf"
    if v != v:
        return "NaN"
    return repr(float(v)) if not float(v).is_integer() else f"{float(v):.1f}"


def _esc(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(names: Sequence[str], values: Sequence[str], extra: str = "") -> str:
    parts = [f'{n}="{_esc(v)}"' for n, v in zip(names, values)]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


class _Child:
    def __init__(self, parent, key):
        self.p, self.k = parent, key

    def inc(self, amount=1.0):
        self.p._inc(self.k, amount)

    def set(self, value):
        self.p._set(self.k, value)

    def observe(self, value):
        self.p._observe(self.k, value)


class _Metric:
    def __init__(self, kind, name, doc, labelnames=(), buckets=None):
        self.kind, self.name, self.doc, self.labelnames = kind, name, doc, tuple(labelnames)
        self.buckets = tuple(buckets or ()) + (math.inf,) if kind == "histogram" else ()
        self.values: dict = {}
        self.lock = threading.Lock()
        if not self.labelnames and kind != "histogram":
            self.values[()] = 0.0

    def labels(self, *values, **kw):
        if kw:
            values = tuple(kw[n] for n in self.labelnames)
        return _Child(self, tuple(str(v) for v in values))

    def inc(self, amount=1.0):
        self._inc((), amount)

    def dec(self, amount=1.0):
        self._inc((), -amount)

    def set(self, value):
        self._set((), value)

    def observe(self, value):
        self._observe((), value)

    def _inc(self, k, a):
        with self.lock:
            self.values[k] = self.values.get(k, 0.0) + a

    def _set(self, k, v):
        with self.lock:
            self.values[k] = float(v)

    def _observe(self, k, v):
        with self.lock:
            h = self.values.setdefault(k, [[0] * len(self.buckets), 0.0, 0])
            for i, b in enumerate(self.buckets):
                if v <= b:
                    h[0][i] += 1
            h[1] += v
            h[2] += 1

    def render(self) -> list[str]:
        name = self.name + ("_total" if self.kind == "counter" else "")
        out = [f"# HELP {name} {self.doc}", f"# TYPE {name} {self.kind}"]
        with self.lock:
            items = sorted(self.values.items())
        for k, v in items:
            if self.kind == "histogram":
                counts, s, n = v
                for b, c in zip(self.buckets, counts):
                    out.append(f"{self.name}_bucket{_labels(self.labelnames, k, _le(b))} {_fmt(c)}")
                out.append(f"{self.name}_sum{_labels(self.labelnames, k)} {_fmt(s)}")
                out.append(f"{self.name}_count{_labels(self.labelnames, k)} {_fmt(n)}")
            else:
                out.append(f"{name}{_labels(self.labelnames, k)} {_fmt(v)}")
        return out


def _le(b) -> str:
    return 'le="' + _fmt(b) + '"'


class _Registry:
    def __init__(self):
        self.metrics: list[_Metric] = []

    def add(self, m):
        self.metrics.append(m)
        return m

    def render(self) -> bytes:
        lines = []
        for m in self.metrics:
            lines.extend(m.render())
        return ("\n".join(lines) + "\n").encode()


# ------------------------------------------------------------------------------------------------ public facade
class ServerMetrics:
    """All server metrics. ``engine_stats`` is called at scrape time and must be cheap and thread safe."""

    def __init__(self, engine_stats: Optional[Callable] = None, use_prometheus_client: Optional[bool] = None,
                 window_s: float = 30.0):
        use = HAVE_PROMETHEUS_CLIENT if use_prometheus_client is None else (use_prometheus_client and
                                                                           HAVE_PROMETHEUS_CLIENT)
        self.backend = "prometheus_client" if use else "builtin"
        self.engine_stats = engine_stats
        self.window_s = window_s
        self._tok_window: deque = deque()
        self._tok_lock = threading.Lock()
        if use:
            self.registry = CollectorRegistry(auto_describe=True)
            mk = self._mk_pc
        else:
            self.registry = _Registry()
            mk = self._mk_builtin
        p = "expertflow_"
        self.requests = mk("counter", p + "requests", "HTTP requests by endpoint and status code",
                           ("endpoint", "status"))
        self.errors = mk("counter", p + "request_errors", "Failed requests by endpoint and error code",
                         ("endpoint", "code"))
        self.in_flight = mk("gauge", p + "requests_in_flight", "Requests admitted and running on the engine")
        self.queue_depth = mk("gauge", p + "queue_depth", "Requests waiting for an engine slot")
        self.ttft = mk("histogram", p + "time_to_first_token_seconds", "Time from request arrival to first token",
                       (), LATENCY_BUCKETS)
        self.itl = mk("histogram", p + "inter_token_latency_seconds", "Gap between consecutive emitted tokens",
                      (), ITL_BUCKETS)
        self.e2e = mk("histogram", p + "e2e_latency_seconds", "Time from request arrival to the last token",
                      ("endpoint",), LATENCY_BUCKETS)
        self.queue_wait = mk("histogram", p + "queue_wait_seconds", "Time from arrival to admission", (),
                             LATENCY_BUCKETS)
        self.prompt_tokens = mk("counter", p + "prompt_tokens", "Prompt tokens processed")
        self.completion_tokens = mk("counter", p + "completion_tokens", "Completion tokens generated")
        self.tokens_per_s = mk("gauge", p + "generation_tokens_per_second",
                               f"Completion tokens per second over the last {window_s:g} s")
        self.engine_gauges = {
            "requests_completed": mk("gauge", p + "engine_requests_completed", "EngineStats.requests_completed"),
            "tokens_per_s": mk("gauge", p + "engine_tokens_per_second", "EngineStats.tokens_per_s"),
            "mean_ttft_s": mk("gauge", p + "engine_mean_ttft_seconds", "EngineStats.mean_ttft_s"),
            "mean_itl_s": mk("gauge", p + "engine_mean_itl_seconds", "EngineStats.mean_itl_s"),
            "world_size": mk("gauge", p + "engine_world_size", "EngineStats.world_size"),
            "moe_imbalance_mean": mk("gauge", p + "engine_moe_imbalance_mean",
                                     "Mean over layer steps of max/mean rank load (EngineStats.moe_imbalance_mean)"),
            "gpu_memory_bytes": mk("gauge", p + "engine_gpu_memory_bytes", "EngineStats.gpu_memory_bytes"),
        }
        for g in self.engine_gauges.values():
            g.set(float("nan"))
        self.engine_info = mk("gauge", p + "engine_info", "Engine configuration (value is always 1)",
                              ("model", "dispatch", "placement"))
        self._engine_seen: set = set()

    # metric constructors
    def _mk_pc(self, kind, name, doc, labels=(), buckets=None):
        cls = {"counter": _pc.Counter, "gauge": _pc.Gauge, "histogram": _pc.Histogram}[kind]
        kw = dict(registry=self.registry, labelnames=labels)
        if kind == "histogram":
            kw["buckets"] = buckets
        return cls(name, doc, **kw)

    def _mk_builtin(self, kind, name, doc, labels=(), buckets=None):
        return self.registry.add(_Metric(kind, name, doc, labels, buckets))

    # recording helpers
    def record_tokens(self, n: int, now: Optional[float] = None):
        if n <= 0:
            return
        self.completion_tokens.inc(n)
        now = time.monotonic() if now is None else now
        with self._tok_lock:
            self._tok_window.append((now, n))

    def _window_rate(self) -> float:
        now = time.monotonic()
        with self._tok_lock:
            while self._tok_window and self._tok_window[0][0] < now - self.window_s:
                self._tok_window.popleft()
            total = sum(n for _, n in self._tok_window)
        return total / self.window_s

    def update_engine(self, stats, model: str = ""):
        if stats is None:
            return
        for k, g in self.engine_gauges.items():
            v = getattr(stats, k, None)
            g.set(float("nan") if v is None else float(v))
        self.engine_info.labels(model, str(getattr(stats, "dispatch", "")),
                                str(getattr(stats, "placement", ""))).set(1)

    def render(self) -> bytes:
        self.tokens_per_s.set(self._window_rate())
        if self.backend == "prometheus_client":
            return _pc.generate_latest(self.registry)
        return self.registry.render()
