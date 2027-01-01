import unittest
from importlib.util import find_spec

import numpy as np

from expertflow.placement import Placement
from expertflow.replay_screen import FORECAST, features, forecast, screen
from expertflow.replica_lookup import DeviceLookup, build_lookup, choose_np


def example():
    arm = dict(dispatch="hash", requests=[dict(rid="x", gpu=0)], steps=[[0, 1, [], [1, 0]]],
               placement_slots={"0": [[0, 1], [1, 2]]}, routes={"0": [[["x", 0, 0, [0, 1], [0, 0]]]]})
    return dict(schema="expertflow-replay/1", world=2, model=dict(experts=3, top_k=2),
                arms=dict(baseline=arm), scenario="fixture")


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.p = Placement([[0, 1], [1, 2], [1, 3]], 4)

    def test_local_and_valid(self):
        for rank in range(3):
            lookup = build_lookup(self.p, rank)
            ids = np.tile(np.arange(4), 64)
            idx = choose_np(lookup, ids, np.arange(len(ids)), 9)
            dst = self.p.replica_table()[0][ids, idx]
            self.assertTrue(self.p.holds()[ids, dst].all())
            self.assertTrue((dst[self.p.holds()[ids, rank]] == rank).all())

    def test_invalid_table(self):
        for rank, phases in ((3, 1), (0, 0)):
            with self.assertRaises(ValueError):
                build_lookup(self.p, rank, phases)

    def test_cost(self):
        self.assertEqual(features(np.array([[0, 1], [1, 2]]), np.array([0, 2]),
                                  np.array([[0, 2], [2, 3]]), self.p), (2, 2, 2))

    def test_forecasts(self):
        h = [(1, np.array([1., 0.])), (2, np.array([0., 1.]))]
        for name in FORECAST:
            pred = forecast(h, name, 3, 2)
            self.assertAlmostEqual(sum(pred), 1.)
            self.assertTrue((pred >= 0).all())
        np.testing.assert_allclose(forecast(h, "ema25", 2, 2), [0.75, 0.25])

    def test_screen(self):
        rows = list(screen(example()))
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(r["tv"] == 0.5 for r in rows if r["tv"] is not None))

    def test_corruption(self):
        data = example()
        data["arms"]["baseline"]["routes"]["0"][0][0][4][1] = 1
        with self.assertRaisesRegex(ValueError, "hash reconstruction"):
            list(screen(data))

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_device(self):
        import torch
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            obj = DeviceLookup(self.p, 0, device)
            for size in (0, 1, 128):
                ids = torch.arange(size, device=device) % 4
                ti = torch.arange(size, device=device) // 2
                dst, slot, idx = obj.choose(ids, 0, 3, token_index=ti)
                np.testing.assert_array_equal(idx.cpu().numpy(),
                                              choose_np(build_lookup(self.p, 0), ids.cpu().numpy(), ti.cpu().numpy(), 3))
                np.testing.assert_array_equal(self.p.slots[dst.cpu().numpy(), slot.cpu().numpy()], ids.cpu().numpy())
            self.p.version += 1
            with self.assertRaises(ValueError):
                obj.choose(ids, 0, 3, token_index=ti)
