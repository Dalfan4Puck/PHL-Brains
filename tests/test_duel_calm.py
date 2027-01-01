"""Run without a game host, human recordings or a trained wrist."""

import unittest
import numpy as np
from research.duel import calm, data, mind


class Arrival(unittest.TestCase):
    def test_complete_window_no_peeking_into_next_play(self):
        o = np.zeros((2, data.N, 92), "f")
        o[..., [17, 29]] = 8
        valid = np.ones((2, data.N), bool)
        valid[1, 15:] = False
        touch = np.zeros((*valid.shape, 4), bool)
        touch[0, 7, 3] = True
        o[0, 10, 17] = 2
        o[1, 15, 17] = 2
        use, y = calm.targets(o, valid, touch)
        np.testing.assert_array_equal(use[1], data.CLOCK[:-1] + 42 <= data.CLOCK[15])
        np.testing.assert_array_equal(np.flatnonzero(y[0, :, 2]), np.arange(2, 11))
        self.assertFalse(y[1].any())
        self.assertEqual(y[0, 7].tolist(), [False, True, True])
        self.assertFalse(y[0, 2, 1])
        valid[0, 1] = False
        with self.assertRaisesRegex(ValueError, "clock"):
            calm.targets(o, valid, touch)

    def test_single_view_equals_batch_without_future(self):
        rng = np.random.default_rng(419)
        obs = rng.normal(size=(3, 12, 92)).astype("f")
        batch = calm.features(obs, mind.past(obs, 1), mind.past(obs, 3))
        for k in (0, 1, 3, 8):
            now = calm.features(obs[:, k], obs[:, max(0, k - 1)], obs[:, max(0, k - 3)])
            np.testing.assert_array_equal(now, batch[:, k])

    def test_recall_and_distance_are_both_needed(self):
        flags = np.ones((100, 2), bool)
        labels = flags[:, [0, 1, 1]].copy()
        labels[50:] = False
        pred = labels.astype("f")
        self.assertTrue(calm.approved(calm.report(labels, flags, pred)))
        pred[0] = 0
        self.assertFalse(calm.approved(calm.report(labels, flags, pred)))
        self.assertFalse(calm.approved(calm.report(labels, flags, np.ones_like(pred))))


class Drive(unittest.TestCase):
    def setUp(self):
        self.o = np.zeros((1, 92), "f")
        self.belief = np.zeros((1, 21), "f")
        size = calm.features(self.o, self.o, self.o).shape[1]
        self.net = calm.Approach(size)
        for p in self.net.parameters():
            p.data.zero_()
        self.net.layers[-1].bias.data.fill_(-10)
        self.player = calm.Quiet((self.net.eval(), np.zeros(size, "f"), np.ones(size, "f")))

    def feed(self):
        self.player.reset()
        orders = np.zeros((4, 1, 8), "f")
        orders[1:, 0, :5] = 1
        orders[1:, 0, 5:] = [[0, 20, 0], [1, 27, 6], [0, 19, 12]]
        for prior, request in zip(orders[:-1], orders[1:], strict=True):
            result = self.player.act(self.o, self.o, self.o, self.belief, prior, request)
        self.assertEqual(orders[-1, 0, 6], 19)
        return result[0]

    def test_only_reversing_axes_are_affected_and_restart(self):
        np.testing.assert_array_equal(self.feed(), [1, 1, 1, 1, 1, 1, 24.5, 12])
        self.assertEqual(self.player.output[-1], 1)
        self.player.reset()
        self.assertIsNone(self.player.before)
        self.assertFalse(any(self.player.output))
        np.testing.assert_array_equal(self.feed(), [1, 1, 1, 1, 1, 1, 24.5, 12])

    def test_either_reader_can_release_full_motion(self):
        self.belief[0, 5] = 0.33
        np.testing.assert_array_equal(self.feed()[5:], [0, 19, 12])
        self.belief[0, 5] = 0
        self.net.layers[-1].bias.data[2] = 8
        np.testing.assert_array_equal(self.feed()[5:], [0, 19, 12])
        self.assertEqual(self.player.output[-1], 0)

    def test_no_immediate_reverse_at_three_degrees(self):
        w = np.array([[0, 27, 12], [1, 34, 23], [1, 31, 20]], "f")
        self.assertFalse(calm.reversals(*w).any())
