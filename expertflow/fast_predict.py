"""Causal CPU predictors for the V3 replay. Use one instance per layer and sequence."""
from __future__ import annotations

import numpy as np


try:
    from . import _predict_cpu as native
except ImportError:
    native = None


def route_fast(top, src, p, pred, margin, bias):
    if native is not None:
        return native.route(top, src, p.replica_table()[0], pred, margin, bias)
    from .replay_screen import redirect
    return redirect(top, src, p, pred, margin, bias)


class Predictor:
    """Read .prediction before observe(). Treat the prediction as read-only.

    Inputs are the completed step's float64 primary-rank shares. No current-step
    observation is available at prediction time. Reset by constructing a fresh object.
    """

    def __init__(self, name, ranks):
        if ranks < 1:
            raise ValueError("positive rank count required")
        self.ranks = ranks
        self.prediction = np.full(ranks, 1 / ranks)
        self.count = 0
        if name in ("ema25", "ema75"):
            self.alpha = 0.25 if name == "ema25" else 0.75
            self.beta = 1.0 - self.alpha
            self.update = self._ema
        elif name in ("mean4", "mean16"):
            self.width = 4 if name == "mean4" else 16
            # A mirrored ring makes the last window contiguous in time order.
            # Subtracting the oldest value from a running sum can change low bits.
            self.ring = np.empty((2 * self.width, ranks), dtype=np.float64)
            self.update = self._mean
        else:
            raise ValueError(name)

    def observe(self, x):
        if x.shape != (self.ranks,) or x.dtype != np.float64:
            raise ValueError("expected float64 rank vector")
        self.update(x)
        self.count += 1

    def _ema(self, x):
        if not self.count:
            self.prediction = x.copy()
        elif native is not None:
            self.prediction = native.ema(self.prediction, x, self.alpha)
        else:
            self.prediction = self.alpha * x + self.beta * self.prediction

    def _mean(self, x):
        width = self.width
        pos = self.count % width
        self.ring[pos] = self.ring[pos + width] = x
        n = min(self.count + 1, width)
        end = pos + width + 1
        if native is not None and self.ranks > 1:
            self.prediction = native.mean_window(self.ring, end - n, n)
        else:
            self.prediction = self.ring[end - n:end].sum(axis=0) / n
