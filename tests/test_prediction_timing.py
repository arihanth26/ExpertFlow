import unittest
from unittest.mock import patch

import numpy as np

from expertflow import fast_predict as fp
from expertflow.placement import Placement
from expertflow.prediction_timing import NAMES
from expertflow.replay_screen import forecast, redirect


class PredictTests(unittest.TestCase):
    def verify(self):
        rng = np.random.default_rng(1234)
        for ranks in (1, 2, 3, 8, 17):
            for name in NAMES:
                state = fp.Predictor(name, ranks)
                history = []
                for _ in range(49):
                    ref = forecast(history, name, 1, ranks)
                    self.assertEqual(ref.tobytes(), state.prediction.tobytes())
                    share = rng.dirichlet(np.ones(ranks))
                    history.append((1, share))
                    state.observe(share)
                self.assertEqual(state.count, 49)

    def test_numpy(self):
        with patch.object(fp, "native", None):
            self.verify()

    @unittest.skipIf(fp.native is None, "build optional extension")
    def test_compiled(self):
        self.verify()

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            fp.Predictor("unknown", 8)
        with self.assertRaises(ValueError):
            fp.Predictor("ema25", 8).observe(np.zeros(7))

    @unittest.skipIf(fp.native is None, "build optional extension")
    def test_bad_index(self):
        for e in (-1, 1, 20):
            with self.assertRaises(ValueError):
                fp.native.route(np.array([[e]]), np.array([0]), np.array([[0]]), np.ones(1), 0., 0.)

    def test_routes(self):
        rng = np.random.default_rng(33)
        p = Placement([[0, 1, 2], [0, 2, 3], [0, 3, 4]], 5)
        for n in (0, 1, 32, 128):
            top = rng.integers(0, 5, (n, 4))
            src = rng.integers(0, 3, n)
            for pred in (np.full(3, 1 / 3), np.array([0.4, 0.35, 0.25]), rng.dirichlet(np.ones(3))):
                for margin, bias in ((0., 0.), (0.05, 0.1)):
                    args = (top, src, p, pred, margin, bias)
                    np.testing.assert_array_equal(fp.route_fast(*args), redirect(*args))
