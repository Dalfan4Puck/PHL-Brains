import unittest
import numpy as np

from research.duel import keepclose, nextforecast, nextpractice, nexttouch as t
from research.mentor import student


class NextTouchTests(unittest.TestCase):
    def setUp(self):
        self.o = np.zeros((2, 22, 92), "f")
        self.o[:, :, 10] = np.array([1.0, -1.0])[:, None]
        self.o[:, :, 14] = 1.0
        self.o[:, :, 15:17] = [0.48, 1.4]
        self.o[:, :, 24:26] = [0.25, 1.45]
        self.o[1, :, [15, 24]] *= -1
        self.o[:, :, 82] = 4
        self.act = np.zeros((2, 22, 8), "f")
        self.act[:, :, 6] = np.arange(22)
        self.act[:, :, 7] = np.arange(22) * self.o[:, :, 10] * 2
        self.valid = np.ones((2, 22), bool)
        self.owner = np.ones((2, 22), "i1")
        self.touch = np.zeros((2, 22, 4), bool)
        self.touch[:, 6, 2] = True

    def targets(self):
        return t.labels(self.o, self.act, self.owner, self.touch, self.valid)

    def test_limit_velocity_and_refuse_extra_reversal(self):
        old = np.zeros((1, 8), "f")
        old[0, 6:8] = [10.0, -15.0]
        prior = np.zeros_like(old)
        base = prior.copy()
        base[0, 6:8] = [1.9, 16.9]
        changed = keepclose.steer(old, prior, base, np.full(2, 4.0))
        self.assertEqual(changed[0, 6], base[0, 6])
        self.assertEqual(changed[0, 7], 17.0)
        target = prior.copy()
        target[0, 5:] = [4.0, -22.0, 12.0]
        out = keepclose.steer(old, prior, target, np.full(2, -3.0))
        self.assertEqual(out[0, 6], target[0, 6])
        np.testing.assert_array_equal(out[0, :6], target[0, :6])
        self.assertTrue(np.all(abs(out[0, 6:] - target[0, 6:]) <= keepclose.LIMIT + 1e-5))

    def test_reset_and_ownership(self):
        import torch

        class Cue:
            def __call__(self, x, state):
                output = torch.zeros((1, 1, 11))
                output[0, 0, [0, 1]] = 5.0
                output[0, 0, 7:] = 0.5
                return output, 1

        hand = keepclose.KeepClose((Cue(), np.zeros(122, "f"), np.ones(122, "f")))
        obs = self.o[0:1, 6]
        obs[:, 17] = 2.0
        own = np.array([[0.0, 1.0, 0.0]])
        before = np.zeros((1, 8), "f")
        for step in range(5):
            out = hand.act(obs, obs, obs, own, before, before)
            self.assertEqual(hand.output[-1], step == 4)
        self.assertGreater(out[0, 6], 0)
        their = np.array([[0.0, 0.0, 1.0]])
        self.assertIs(hand.act(obs, obs, obs, their, before, before), before)
        self.assertEqual(hand.output[-1], 0)
        hand.reset()
        self.assertIsNone(hand.state)
        self.assertEqual(hand.count, 0)
        self.assertIs(hand.act(obs, obs, obs, own, before, before), before)

    def test_loss_forecast_stops_at_the_last_real_read(self):
        own = np.zeros(80, "i1")
        own[55] = 5
        use, lost = nextforecast.intervals(own, np.arange(0, 81, 4))
        self.assertEqual(list(np.flatnonzero(use[0])), list(range(4, 11)))
        self.assertFalse(lost[0, 4])
        self.assertTrue(lost[0, 5])
        self.assertFalse(use[1].any())
        with self.assertRaises(ValueError):
            nextforecast.intervals(own, np.arange(0, 79, 4))

    def test_calibration_partitions(self):
        values = np.zeros((6, 8))
        values[:, 3] = [0, 0.2, 0.499, 0.5, 0.8, 1.0]
        values[5, 5] = 1.0
        report = nextforecast.stats(values)
        self.assertEqual([d["samples"] for d in report["defender"]], [6, 1, 2, 1, 2])
        self.assertEqual(report["defender"][-1]["observed"], 0.5)
        self.assertEqual(report["carrier"][0]["samples"], 0)

    def test_advantage_requires_sustained_possession(self):
        a = dict(skating=180, margin=-167, ga=1, oneSecond=12, flicks=116)
        b = dict(a, skating=181, margin=-166)
        self.assertTrue(nextpractice.better(b, a))
        for k, v in (("oneSecond", 11), ("ga", 2), ("flicks", 117), ("margin", -167), ("skating", 180)):
            self.assertFalse(nextpractice.better(dict(b, **{k: v}), a))

    def test_no_future_or_requested_aim(self):
        old = t.observations(self.o, self.act)
        self.act[:, 7:, 5:8] = 12
        self.o[:, 8:, :] = 7
        new = t.observations(self.o, self.act)
        np.testing.assert_array_equal(old[:, :8], new[:, :8])
        self.act[0, 7, 1] = 1.0
        self.assertFalse(np.array_equal(old[0, 7], t.observations(self.o, self.act)[0, 7]))

    def test_stream_matches_batch(self):
        old = t.observations(self.o, self.act)
        before = prior = self.act[:, 0].copy()
        prior[:, 5:8] = student.reset_wrist(self.o[:, 0]) * student.flip(self.o[:, 0, 10])
        for j in range(22):
            x = t.sense(self.o[:, j], self.o[:, max(0, j - 1)], prior, before, self.act[:, j, :5])
            np.testing.assert_allclose(x, old[:, j], rtol=1e-5, atol=1e-4)
            before, prior = prior, self.act[:, j]

    def test_two_hands_and_future_touch(self):
        use, y = self.targets()
        np.testing.assert_allclose(y[:, 6, 3:] * t.SCALE, [[1, 2, 1, 2]] * 2)
        self.assertTrue(use[:, 6].all())
        self.assertFalse(use[:, 7, 3].any())
        self.assertFalse(use[:, 13:].any())
        self.assertFalse(use[:, :4].any())
        self.owner[0, 15] = 2
        self.owner[1, 9] = 0
        use, y = self.targets()
        np.testing.assert_array_equal(y[:, 6, :3], [[1, 1, 1], [1, 1, 0]])
        self.assertFalse(use[:, 6, 3].any())
        self.assertTrue(use[:, 6, 1].all())

    def test_stops_and_bounds(self):
        self.valid[0, 15:] = False
        self.act[1, 7, 7] = 64
        mask, _ = self.targets()
        self.assertFalse(mask[0, 6].any())
        self.assertFalse(mask[1, 6, 2:].any())
        self.assertTrue(mask[1, 6, :2].all())
        self.valid[0, -1] = True
        with self.assertRaises(ValueError):
            self.targets()
