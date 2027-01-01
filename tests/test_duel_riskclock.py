import unittest
import numpy as np
from research.duel import riskclock as r, replyclock


class TestHold(unittest.TestCase):
    def test_windows(self):
        times = replyclock.clock(14)
        owner = np.zeros(times[-1], "i1")
        self.assertEqual(r.extract(owner, 5, 14), [(1, 4, True, False, False, False)])
        owner[:] = 5
        self.assertEqual(r.extract(owner, 0, 14), [(1, 4, False, False, False, False)])
        self.assertEqual(r.extract(owner, 0, 13), [])
        owner[times[6]] = -1
        self.assertEqual(r.extract(owner, 0, 14), [(1, 4, False, False, False, True)])
        owner[times[7] - 1] = 0
        self.assertEqual(r.extract(owner, 0, 14), [(1, 4, False, True, True, True)])
        owner[times[3] - 1] = 0
        self.assertEqual(r.extract(owner, 0, 14), [])
        with self.assertRaises(ValueError):
            r.extract(owner[:5], 5, 14)

    def test_separate_spills(self):
        rows = np.array([[0, 0.91, 0.2, 0.12, 1, 0, 1, 0.7], [0, 0.83, 0.8, 0.6, 1, 1, 1, 0.5]])
        b = r.bins(rows)
        self.assertEqual([q["n"] for q in b["defender"]["loss"]], [0, 1, 0, 1])
        self.assertEqual(b["carrier"]["all"]["n"], 0)
        self.assertAlmostEqual(b["defender"]["all"]["stolen"], 0.5)
        self.assertAlmostEqual(b["defender"]["all"]["lost"], 1.0)
