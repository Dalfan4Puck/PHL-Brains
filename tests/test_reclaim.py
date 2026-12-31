import unittest
from types import SimpleNamespace

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import continuation, mind, reclaim, regrip, revisit, spar


class AfterContact(unittest.TestCase):
    def setUp(self):
        self.o = np.zeros((1, 152), "f")
        self.o[0, 10] = 1
        self.o[0, 17] = 1.5
        self.o[0, 29] = 0.25
        self.o[0, 82] = 2.1
        self.feet = np.zeros((1, 8), "f")
        self.belief = np.zeros((1, 11 + 2 * len(mind.HORIZONS)), "f")
        self.z = np.zeros(12, "f")
        self.z[7] = 0.76
        self.z[8] = 0.13

    def player(self, k):
        r = reclaim.Response(None, lambda x: k)
        r.reader.estimate = lambda *args: (self.z, None)
        return r

    def advance(self, p):
        cmd = self.feet.copy()
        p.skate(self.o, self.o, self.o, self.belief, self.feet, cmd)
        return p.reach(self.o, self.feet, cmd)[0]

    def test_displayed_stride_matches_applied_direction_and_speed(self):
        self.belief[0, 2] = 0.82
        for hand in (-1, 1):
            self.o[0, 10] = hand
            for stride in range(1, reclaim.STRIDES):
                player = self.player(stride)
                self.advance(player)
                result = self.advance(player)
                turn, speed, wrist = player.choice
                self.assertEqual(result[0, 0], hand * spar.TURN[turn])
                np.testing.assert_array_equal(result[0, 1:5], spar.DRIVE[speed])
                self.assertEqual(wrist, 0)

    def test_detector_has_to_see_the_previous_grip(self):
        self.assertEqual(reclaim.seen([], self.z), 0)
        self.assertEqual(reclaim.seen([[0.1, 0.9, 0]], self.z), 0)
        self.assertEqual(reclaim.seen([[0.2, 0.1, 0.7]], self.z), 1)
        self.assertEqual(reclaim.seen([[0.1, 0.8, 0.1]], self.z[[*range(7), 8, 7, 9, 10, 11]]), -1)

    def test_up_to_six_requests_and_no_trigger_on_reset(self):
        self.belief[0, 2] = 0.82
        p = self.player(1)
        self.assertTrue(np.array_equal(self.advance(p), self.feet))
        for _ in range(spar.SPAN):
            np.testing.assert_array_equal(self.advance(p)[0, :5], reclaim.ACTIONS[1, :5])
        np.testing.assert_array_equal(self.advance(p), self.feet)
        self.assertEqual(p.changes, 6)
        self.assertEqual(p.first[0], 1)
        self.assertEqual(p.first[1].shape, (spar.INPUT + 13,))
        p.reset()
        np.testing.assert_array_equal(self.advance(p), self.feet)

    def test_pickup_ends_the_intervention_and_left_hand_flips(self):
        self.o[0, 10] = -1
        self.belief[0, 2] = 0.8
        p = self.player(1)
        self.advance(p)
        self.assertEqual(self.advance(p)[0, 0], 1)
        self.belief[0, :3] = [0.1, 0.9, 0]
        np.testing.assert_array_equal(self.advance(p), self.feet)
        self.assertEqual(p.changes, 1)

    def test_wrist_stays_out_of_legs_and_releases_at_distance(self):
        self.belief[0, 2] = 0.7
        p = self.player(reclaim.STRIDES)
        self.advance(p)
        act = self.advance(p)
        self.assertLess(act[0, 7], 0)
        self.assertEqual(act[0, :7].sum(), 0)
        self.o[0, 29] = 3.5
        np.testing.assert_array_equal(self.advance(p), self.feet)

    def test_geometry_distinguishes_two_directions_at_rest(self):
        x = np.zeros((2, spar.INPUT + 13), "f")
        x[:, 63] = [-0.7, 0.7]
        f = regrip.keys(x)
        self.assertTrue(np.isfinite(f).all())
        self.assertEqual(f.shape[:2], (2, reclaim.N))
        self.assertFalse(np.array_equal(f[0], f[1]))
        self.assertEqual(f.dtype, np.float32)

    def test_conflicting_repeats_cannot_certify_a_play(self):
        count = reclaim.N + 1
        y = np.zeros((5, count, len(continuation.FIELDS)), "f")

        def at(k):
            return continuation.FIELDS.index(k)

        y[:, :, at("clock")] = 150
        y[:, 0, at("own")] = 0.04
        y[:, 2, at("own")] = 0.4
        y[1, -1, at("them")] = 0.5
        y[2, -1, at("goal")] = 1
        y[3, 2, at("impact")] = 1
        mask = regrip.stable(y, np.array([0, 0, 0, 0, 0.3]))
        self.assertEqual(mask.tolist(), [True, False, False, False, False])
        labels = regrip.targets(y)
        self.assertFalse(labels[:, 0].any())
        self.assertAlmostEqual(float(labels[0, 2, 1]), 0.57, places=6)
        measured = regrip.report(y, np.full(5, 2), mask, np.ones((5, count)))
        self.assertEqual(measured["changed"], 1)
        self.assertGreater(measured["margin"], 0.50)
        self.assertFalse(regrip.passes(measured))

    def test_roles_share_the_opening_and_remain_distinct(self):
        left = dict(route=np.array([[7, 82, 5, 4], [17, 40, 0, 8]]), side=np.array([0, 1]))
        right = dict(route=np.array([[7, 82, 5, 4]]), side=np.array([1]))
        info = dict(seed=31, models=["test"], partial=False, attempts=2)
        spec = dict(info, models=["test", "opposite-seat"])
        both, d = regrip.combine((left, info), (right, spec))
        self.assertEqual(d["shared"], 1)
        self.assertEqual(d["attempts"], 4)
        self.assertEqual(both["route"][:, 0].tolist(), [7, 17, 7])
        with self.assertRaises(ValueError):
            regrip.combine((left, info), (right, info))
        with self.assertRaises(ValueError):
            regrip.combine((left, info), (dict(right, side=np.array([0])), spec))
        right["route"][0, 1] = 81
        with self.assertRaises(ValueError):
            regrip.combine((left, info), (right, spec))

    def test_cold_repeat_includes_the_entire_approach(self):
        from unittest.mock import patch

        cmd = [np.zeros((2, 3), "f") for _ in range(3)]
        a = SimpleNamespace(commands=cmd, raw=cmd, frames=[0])
        b = SimpleNamespace(commands=cmd, raw=[x.copy() for x in cmd], frames=[0])
        with patch.object(revisit.runner, "state_hash", return_value="ok"):
            b.raw[2][1, 0] = 1
            self.assertTrue(revisit.matched(a, b, 2, 2))
            b.raw[1][0, 1] = 1e-6
            self.assertFalse(revisit.matched(a, b, 2, 2))
            self.assertFalse(revisit.matched(a, b, 2, 1))
