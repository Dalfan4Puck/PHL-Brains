"""Two-command loose puck receptions on the skater's own clock."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import receive as r, receivefit as fit, motion, native
from research.mentor import student


class ReceiveTests(unittest.TestCase):
    def setUp(self):
        n = 2
        o = np.zeros((n, 92), "f")
        o[:, 10] = [1, -1]
        o[:, 14] = 1
        o[:, 29] = 0.8
        o[:, 31] = 18
        o[:, 34] = -12
        self.raw = o
        self.begin = np.zeros((n, 3), "f")
        self.order = np.zeros((n, 8), "f")
        self.order[:, 7] = [4, -4]
        self.q = dict(
            raw=o,
            keys=np.broadcast_to(self.order[:, None, None], (2, native.HORIZON, 2, 8)).copy(),
            prior=self.begin,
            previous=self.begin,
            seat=np.arange(n),
        )
        self.y = np.zeros((n, fit.N + 1, len(r.FIELDS)), "f")
        self.y[..., fit.F("last")] = 40

    def test_first_pickup_before_rival(self):
        self.assertEqual(r.new_hold(np.r_[[-1], np.zeros(15), 5], 0), [1, 15, 1, 0, 1])
        self.assertEqual(r.new_hold(np.r_[[-1], np.zeros(15), 5], 5), [16, 0, 0, 1, 0])
        self.assertEqual(r.new_hold(np.full(40, -1), 5), [40, 0, 0, 0, 0])
        self.assertEqual(r.new_hold(np.r_[np.zeros(12), -1, np.zeros(9)], 0)[2], 0)

    def test_on_ice_only_when_free(self):
        read = np.array([[0.7, 0.1, 0.2], [0.4, 0.6, 0]], "f")
        self.assertEqual(r.available_puck(self.raw, read).tolist(), [True, False])
        self.raw[:, 31] = 2
        self.assertFalse(r.available_puck(self.raw, read).any())

    def test_two_hands_and_return(self):
        self.q["keys"][0, 1:, 0, 5] = 1
        self.q["keys"][1, 1:, 1, 5] = -1
        motions = [r.orders(self.q, i) for i in (0, 1)]
        np.testing.assert_array_equal(motions[0] * [-1, 1, -1], motions[1])
        plans = fit.proposed(self.raw, self.begin, self.begin, self.order)
        for i, b in enumerate(motions):
            np.testing.assert_allclose(b[0], self.q["keys"][i, :, i, 5:])
            np.testing.assert_allclose(b[1:, :2, 1:], plans[i, 1:, :, 1:])
            self.assertTrue((np.abs(np.diff(b, axis=1)) <= student.LIMIT + 1e-4).all())
        bad = self.q["keys"]
        bad[0, 3, 0, 6] = 30
        with self.assertRaises(ValueError):
            r.orders(self.q, 0)

    @torch.random.fork_rng(devices=[])
    def test_no_future_input_or_reset_dependence(self):
        response = (
            motion.Motion(65, 15, 16).eval(),
            tuple(np.full(size, k, "f") for size in (65, 15, (3, 6)) for k in (0, 1)),
            {},
        )

        def encode(n):
            return fit.encode(self.raw[:n], self.begin[:n], self.begin[:n], self.order[:n], response)

        x, u = encode(2)
        self.assertEqual(u.shape[:2], (2, fit.N))
        self.q["keys"][:, 1:] = np.nan
        for got, ref in zip(encode(1), (x, u), strict=True):
            np.testing.assert_allclose(got, ref[:1], atol=1e-5)

    def test_utility_and_hold_labels(self):
        y = self.y
        y[0, 6, fit.F("held15")] = 1
        y[0, 6, fit.F("moving")] = 7
        y[0, 6, fit.F("own")] = 0.5
        t = fit.targets(self.raw, self.q["seat"], y)
        idx, _ = fit.choose(np.stack([t, t]))
        np.testing.assert_array_equal(idx, [6, 0])
        flips = fit.snaps(self.q, idx, y)
        counts = fit.compare(y, idx, flips)
        self.assertEqual(counts["selected"]["own"], 20)
        self.assertFalse(fit.qualifies(counts))
        counts["changed"] = 25
        self.assertTrue(fit.qualifies(counts))
        counts["repeat"]["margin"] = 20
        self.assertFalse(fit.qualifies(counts))

    def test_time_of_goal_limits_reversal_count(self):
        self.q["keys"][0, 1:, 0, 7] = -2
        self.y[0, 0, fit.F("last")] = 3
        self.assertEqual(fit.snaps(self.q, np.zeros(2, int), self.y)[0].tolist(), [0, 0, 1])
