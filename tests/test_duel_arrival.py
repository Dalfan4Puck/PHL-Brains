"""Pose prediction and roll targets without a game, weight file or replay."""

import unittest
from types import SimpleNamespace
import numpy as np

from research.duel import address, calm, arrival as a


class Hardware(unittest.TestCase):
    def setUp(self):
        self.obs = np.zeros((1, 92), "f")
        self.obs[0, 2] = 6
        self.obs[0, 10] = 1
        self.obs[0, 17] = 6
        self.signal = np.zeros((1, 21), "f")
        width = calm.features(*([self.obs] * 3)).shape[-1]
        self.reach = calm.Approach(width)
        net = a.Address(47)
        for model in (net, self.reach):
            for p in model.parameters():
                p.data.zero_()
        self.reach.layers[-1].bias.data.fill_(-12)
        net.net[-1].bias.data[4] = 1
        net.net[-1].bias.data[5] = 11

        def scale(n):
            return np.zeros(n, "f"), np.ones(n, "f")

        self.player = address.Grip((self.reach, *scale(width)), (net, *scale(47)))
        self.req = np.array([[1, 1, 1, 0, 0, 2, 10, 0]], "f")

    def act(self):
        self.player.reset()
        for _ in range(3):
            np.testing.assert_array_equal(self.once(), self.req)
        return self.once()

    def once(self):
        return self.player.act(self.obs, self.obs, self.obs, self.signal, self.req, self.req)

    def test_mirrored_hand_and_motion_limits(self):
        v = self.act()
        np.testing.assert_array_equal(v[0, :6], self.req[0, :6])
        self.assertEqual(self.player.output[-1], 1)
        self.assertGreater(v[0, 7], 0)
        self.assertLessEqual(v[0, 7], 17)
        self.obs[0, 10] = -1
        self.assertAlmostEqual(self.act()[0, 7], -v[0, 7])
        self.assertEqual(len(self.player.output), 8)
        self.assertEqual(self.req[0, 7], 0)

    def test_stays_clear_of_a_playable_puck(self):
        self.obs[0, 17] = 2
        np.testing.assert_array_equal(self.act(), self.req)
        self.obs[0, 17] = 5
        self.signal[0, 5] = 0.25
        np.testing.assert_array_equal(self.act(), self.req)
        self.signal[0, 5] = 0
        self.reach.layers[-1].bias.data[1] = 5
        np.testing.assert_array_equal(self.act(), self.req)

    def test_no_extra_reverse_on_release_from_guard(self):
        old = np.array([-1, 25, -30], "f")
        x = address.guide(
            np.array([-1, 16, -24], "f"), old, np.array([0, 20, 0], "f"), np.array([-25, 28], "f")
        )
        self.assertEqual(x[0], 0)
        self.assertGreaterEqual(x[1], 22.25)
        self.assertLessEqual(x[2], -27.25)


class Human(unittest.TestCase):
    @staticmethod
    def build():
        b = np.zeros((16, 10, 13), "f")
        b[:, :, 0] = 18
        b[:, :, 7] = 20
        b[:, :, 5] = 1
        b[:, 0, 0] = 6
        b[:, 0, 2] = -6
        b[:, 0, 7] = np.arange(len(b)) * 0.1 + 5
        b[:, 0, 8] = np.arange(len(b)) * 0.01
        hand = np.ones((1, 10), "f")
        hand[0, 0] = -1
        return SimpleNamespace(
            body=b,
            puck=np.zeros((16, 6), "f"),
            hand=hand,
            flag=np.zeros((16, 10, 7), "f"),
            stretches=lambda: [slice(0, 16)],
        )

    def test_target_never_makes_it_into_the_view(self):
        g = self.build()
        g.flag[3, 0, 6] = -1
        x, now, later = next(a.examples(g, "pickup"))
        g.flag[7, 0, 6] = 2
        g.body[7, 0, 7] += 1
        other, co, next_ = next(a.examples(g, "pickup"))
        np.testing.assert_array_equal(x[0], other[0])
        np.testing.assert_array_equal(co[0], now[0])
        self.assertNotEqual(later[0, 0], next_[0, 0])
        self.assertEqual(next_[0, 3], -2)
        self.assertEqual(co[0, 3], 1)
        self.assertAlmostEqual(co[0, 0], 0.7, places=5)
        self.assertAlmostEqual(later[0, 0], 0.3, places=5)

    def test_transfer_body_frame_and_pitch(self):
        g = self.build()
        x, co, next_ = next(a.examples(g, "pickup"))

        def view(i):
            o = np.zeros((1, 92), "f")
            o[0, 10] = -1
            o[0, 3] = -6
            o[0, 15] = -6
            o[0, 24:27] = g.body[i, 0, [7, 9, 8]] - [6, 0, 0]
            return o

        live = a.observe(view(3), view(2), view(0), np.zeros((1, 3), "f"))
        np.testing.assert_allclose(x[:1], live, atol=1e-5)

        def inverse(tip, y, roll, v):
            return np.column_stack([y * 100, tip[:, 0] * 20])

        _, labels, old, roll = a.target((x, co, next_), inverse)
        np.testing.assert_allclose(a.degrees(labels)[0], [7, 6], atol=1e-5)
        np.testing.assert_allclose(old[0], [3, 14], atol=1e-5)
        self.assertTrue((roll == 0).all())
        self.assertEqual(x.shape[1], 47)

    def test_drop_future_fall_or_bad_roll(self):
        g = self.build()
        g.flag[5, 0, 3] = 1
        x, now, next_ = next(a.examples(g, "pickup"))
        self.assertEqual(len(x), 2)
        next_[0, 3] = 7
        with self.assertRaisesRegex(ValueError, "roll"):
            a.target((x, now, next_), None)

    def test_keep_modes_separate(self):
        y = np.ones((10, 5), "f")
        base = np.zeros((10, 2), "f")
        roll = np.zeros((10, 2), int)
        roll[4, 1] = -2
        pred = np.zeros((10, 14), "f")
        pred[:, :5] = y
        pred[:, 9] = 10
        report = a.compare(pred, y, base, roll)
        self.assertEqual(report["correct"], 9)
        self.assertEqual(report["changedCorrect"], 0)
        self.assertEqual(report["moving"], 0)
        self.assertEqual(report["predicted"], 0)
        self.assertFalse(a.supported({"pickup": report}))
        self.assertTrue(a.supported({"pickup": report, "pursuit": report}))
        self.assertFalse(a.supported({"pickup": report, "pursuit": dict(report, moving=1.0)}))
