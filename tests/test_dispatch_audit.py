from itertools import product
import unittest

import numpy as np

from expertflow.dispatch_audit import bounds, peak_floor
from expertflow.placement import Placement
from expertflow.whole_expert import tuple_table


class TestBounds(unittest.TestCase):
    def test_all_small_instances(self):
        for masks in product(range(1, 8), repeat=4):
            options = np.array(masks)[:, None] & (1 << np.arange(3)) > 0
            exhaustive = min(max(dst.count(r) for r in range(3))
                             for dst in product(*(np.flatnonzero(row) for row in options)))
            self.assertEqual(peak_floor(options), exhaustive)

    def test_incompatible_minima(self):
        p = Placement([[0], [0]], 1)
        self.assertEqual(bounds(p, np.zeros((4, 1), dtype=int), np.zeros(4, dtype=int)), (2, 4, 0))

    def test_bad_placement(self):
        with self.assertRaises(ValueError):
            peak_floor(np.zeros((1, 2), dtype=bool))

    def test_whole(self):
        p = Placement([[0, 1], [1, 2], [1, 3]], 4)
        for activity in (None, [1, 4, 5, 8]):
            dst, slot, idx = tuple_table(p, activity).T
            np.testing.assert_array_equal(p.slots[dst, slot], np.arange(4))
            np.testing.assert_array_equal(p.replica_table()[0][np.arange(4), idx], dst)
        with self.assertRaises(ValueError):
            tuple_table(p, [1, -1, 1, 2])
