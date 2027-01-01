"""Train with both ordinary continuations, never with future ice as an input."""

import unittest
import numpy as np
from research.duel import denial as d, recost as r, repoke


class TestCost(unittest.TestCase):
    def case(self, long=False):
        fs = repoke.FIELDS if long else d.FIELDS
        y = np.zeros((1, d.N + 1, len(fs)), "f")
        y[..., fs.index("clock")] = 400 if long else 140

        def set_(ix, **keys):
            for k, v in keys.items():
                y[0, ix, fs.index(k)] = v

        def costs():
            return (r.targets(y, long, True) - r.targets(y, long, False))[0, :, 0]

        return y, set_, costs

    def test_lose_win(self):
        y, set_, costs = self.case()
        set_([0, -1, 1], clean=1)
        set_(2, clearedFull=1, deniedFull=1)
        self.assertAlmostEqual(costs()[2], -0.95, places=5)
        np.testing.assert_array_equal(costs()[:2], 0)
        set_(-1, clean=0)
        self.assertAlmostEqual(costs()[2], -0.475, places=5)
        self.assertEqual(r.targets(y, False, True).shape, (1, d.N, 11))

    def test_emergency_only(self):
        _, set_, costs = self.case()
        set_(1, clearedFull=1, deniedFull=1)
        set_(2, deniedFull=1)
        set_(3, deniedFull=1, wonFull=1)
        np.testing.assert_array_equal(costs(), 0)
        set_([0, -1], pastBlade=1)
        np.testing.assert_allclose(costs()[:4], [0, 0.79, 0, 0.79], atol=1e-6)
        set_(1, goal=-1)
        self.assertEqual(costs()[1], 0)
        set_([0, -1], deniedFull=1)
        np.testing.assert_array_equal(costs(), 0)

    def test_race(self):
        y, set_, costs = self.case(True)
        set_([0, -1], recovered=1)
        set_(2, recovered=1, comeback=1)
        set_(3, earlyClean=1)
        set_(4, recovered=1)
        np.testing.assert_allclose(costs()[:5], [0, -0.95, -0.95, 0, 0], atol=1e-6)
        set_(1, own=0.25, laterOwn=100, them=0.5, laterThem=100)
        np.testing.assert_allclose(r.targets(y, True, True)[0, 1, 1:3], [0.5, 1.5])
        set_(1, them=np.nan)
        with self.assertRaises(ValueError):
            r.targets(y, True, False)

    def test_one_start_one_vote(self):
        q = np.array([[1, 3, 4], [1, 2, 5], [1, 3, 4], [2, 2, 2]])
        np.testing.assert_allclose(r.emphasis(q), [0.5, 1, 0.5, 1])
        q[2, 0] = 2
        with self.assertRaises(ValueError):
            r.emphasis(q)

    def test_screen(self):
        before = dict(clean=5, wonFull=2, clearedFull=1, own=5, moving=4, ga=1, reversals=8)

        def ok(**changes):
            return r.passes(dict(n=60, active=10, margin=1, before=before, after={**before, **changes}))

        self.assertTrue(ok(clean=6))
        self.assertTrue(ok(clearedFull=2))
        self.assertFalse(ok())
        for bad in (
            dict(clean=4),
            dict(wonFull=0),
            dict(ga=2),
            dict(moving=3),
            dict(own=4),
            dict(reversals=10),
        ):
            self.assertFalse(ok(clearedFull=2, **bad))
