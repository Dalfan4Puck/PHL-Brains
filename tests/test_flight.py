"""Regression checks for the 30 Hz / 100 Hz shot timing mismatch."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from research.flight import run, score, local


@unittest.skipIf(np is None, "Requires NumPy")
class FlightTests(unittest.TestCase):
    def make(self):
        t = np.zeros((1, 23, 18), "f")
        t[0, :, 17] = 1
        t[0, :, 2] = 22
        t[0, 3:10, 6] = 1
        t[0, 3:10, 7] = 0.1
        t[0, 3, 7] = 2
        t[0, 3:, 5] = 35
        return t

    def test_sweep_after_first_push(self):
        t = self.make()
        # Straight during the largest impulse, turned well wide by the end of contact.
        t[0, 8:, 3] = 13.0
        u = score.separate(t, np.zeros((1, 3)))[0]
        self.assertEqual(u[7], 10)
        self.assertEqual(u[1], 1)
        self.assertEqual(u[2], 0)
        self.assertGreater(u[8], 6.0)

    def test_leaves_straight(self):
        t = self.make()
        t[0, 3:9, 3] = -18.0
        a = score.separate(t, np.zeros((1, 3)))[0]
        self.assertEqual(a[2], 1)
        self.assertEqual(a[5], 35)
        self.assertEqual(a[7], 10)
        self.assertEqual(a[8], 0.0)

    def test_too_early_or_not_ours(self):
        t = self.make()
        # Four clear ticks, then the recorded trial stops.
        q = t[:, :14]
        self.assertFalse(score.separate(q, np.zeros((1, 3)))[0, 1])
        q[0, 13, 16] = 1.0
        self.assertTrue(score.separate(q, np.zeros((1, 3)))[0, 1])
        t[:, :, 6:8] = 0
        self.assertFalse(score.separate(t, np.zeros((1, 3)))[0, 1])

    def test_recontact_resets_clock(self):
        t = self.make()
        t[0, 13, 6:8] = 1
        t[0, 15:, 5] = 29
        y = score.separate(t, np.zeros((1, 3)))[0]
        self.assertEqual(y[7], 14)
        self.assertEqual(y[5], 29)
        self.assertEqual(y[2], 1)

    def test_estimate_cannot_award_goal(self):
        t = self.make()[0]
        q = dict(
            stats=np.zeros((1, 7)),
            ticks=np.array([0, len(t)]),
            pos=np.array([0, 1]),
            data=t,
            obs=np.zeros((1, 41)),
            y=np.ones((1, 10)),
        )
        self.assertTrue(score.readings(q)[1][0, 2])
        self.assertFalse(score.flags(q).any())
        t[-1, 16] = 1
        self.assertTrue(score.flags(q)[0, [0, 1, 3, 5]].all())
        q["stats"][0, 0] = -1
        self.assertTrue(score.flags(q)[0, 0])
        self.assertFalse(score.flags(q)[0, 1:].any())

    def test_unknown_actors_and_tables(self):
        with self.assertRaises(ValueError):
            run.load("missing")
        with self.assertRaises(ValueError):
            run.sources("missing")
        with self.assertRaises(ValueError):
            local.play_one(None, None, None, 0, "missing")
