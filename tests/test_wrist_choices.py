"""Forecasted PHL paths are proposals. Contact is measured independently."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and torch") from exc

from research.duel import hands, intent, forecast, swing
from research.mentor import student
from tests.test_escape import scene


class Stylist:
    def __call__(self, x):
        line = torch.zeros(1, 4, 3, 3)
        line[:, :, :, 0] = torch.arange(4)[:, None] * 0.1
        return torch.zeros(1, 4), line, torch.ones_like(line) * 0.14


class Inverse:
    def __call__(self, x, plan):
        assert x.shape == (len(plan), 36)
        return plan[:, 0, :2].flip(-1).tanh()


def agent(choose, once=False):
    style = Stylist(), torch.zeros(83), torch.ones(83)
    motor = Inverse(), torch.zeros(36), torch.ones(36)
    net = forecast.Contest(inputs=intent.SIZE)
    risk = net.eval(), torch.zeros(intent.SIZE), torch.ones(intent.SIZE), "approach"
    return hands.Choose((style, motor, risk), choose, once)


def start(h=1):
    o, b = scene()
    o[0, 10] = h
    o[0, 82] = 4
    o[0, 86:88] = [0.0, 3.2]
    u = np.zeros((1, 8), "f")
    u[0, 2] = 1
    u[0, 5:] = [h, 20.0, 15 * h]
    b = np.pad(b, ((0, 0), (0, 10)))
    return o, b, u


class Motion(unittest.TestCase):
    def test_bounds_and_new_eyes(self):
        o, b, u = start()
        bot = agent(lambda x, k: (10, 0.32), True)
        for _ in range(5):
            self.assertIs(bot.act(o, o, o, b, u, u), u)
        self.assertIsNone(bot.first)
        v = bot.act(o, o, o, b, u, u)
        self.assertIsNotNone(bot.first)
        self.assertEqual(bot.first.state.shape, (123,))
        self.assertEqual(bot.first.keys.shape, (hands.N, 42))
        np.testing.assert_array_equal(v[0, :6], u[0, :6])
        self.assertGreater(v[0, 7], u[0, 7])
        # Only the current eye moves. The same earlier motion must now
        # give a different follow-up from the inverse controller.
        a = agent(lambda x, k: (10, 0.32), True)
        for _ in range(6):
            a.act(o, o, o, b, u, u)
        now = o.copy()
        now[0, 24] = 1.5
        slow = bot.act(now, o, o, b, v, v)
        ordinary = a.act(o, o, o, b, v, v)
        self.assertLess(slow[0, 7], ordinary[0, 7])
        self.assertTrue((abs(slow[:, 5:] - v[:, 5:]) <= student.LIMIT + 0.0001).all())
        now[:, 18] = 1.2
        self.assertIs(bot.act(now, o, o, b, v, v), v)
        self.assertEqual(bot.left, 0)
        for _ in range(14):
            self.assertIs(bot.act(o, o, o, b, v, v), v)
        bot.reset()
        self.assertEqual(bot.t, 0)
        self.assertEqual(bot.count, 0)
        self.assertIsNone(bot.first)

    def test_backwards_wrist_and_no_option(self):
        for hand in [-1, 1]:
            o, b, u = start(hand)
            for chosen in (0, 3):
                bot = agent(lambda x, k: (chosen, 0.0))
                for _ in range(6):
                    v = bot.act(o, o, o, b, u, u)
                if chosen:
                    self.assertGreater(hand * (v[0, -1] - u[0, -1]), 0)
                else:
                    self.assertIs(v, u)
                self.assertEqual(bot.count, int(chosen > 0))
                self.assertEqual(v[0, 5], hand)

    def test_mask_keeps_proposals_and_forgets_other_blade(self):
        x = np.ones((2, 123), "f")
        k = np.ones((2, hands.N, 42), "f")
        current, t = swing.mask(x, k, "current")
        self.assertTrue((current[:, 11:13] == 1).all())
        self.assertFalse(current[:, 66:86].any())
        self.assertTrue(t.all())
        reduced, t = swing.mask(x, k, "ordinary")
        self.assertFalse(reduced[:, 11:13].any())
        self.assertFalse(t[:, :, 19:22].any())
        self.assertTrue(t[:, :, 12:15].all())
        self.assertTrue(x.all() and k.all())

    def test_follow_up_control_and_emergency_relief(self):
        y = np.zeros((4, len(swing.NAMES)), "f")
        f = swing.NAMES.index
        y[:, f("clock")] = 130
        y[1:, f("denied")] = 1
        y[2, f("lateClear")] = 1
        y[3, f("lastOwn")] = 1
        neutral, loose, clear, held = swing.values(y)[:, 0]
        self.assertGreater(held, clear)
        self.assertGreater(clear, loose)
        self.assertGreater(clear, neutral)
        # Clearing from behind waives exactly the loose-puck penalty.
        more = y.copy()
        more[:, f("denied")] = 0
        diff = (swing.values(y) - swing.values(more))[:, 0] * 1.8
        np.testing.assert_allclose(diff, [0, -0.10, 0.06, 0.37], atol=1e-6)

    def test_clean_comparison_must_be_repeatable(self):
        y = np.zeros((5, hands.N + 1, len(swing.NAMES)), "f")
        f = swing.NAMES.index
        y[:, :, f("clock")] = 130
        y[0, -1, f("them")] = 0.35
        y[1, -1, f("direct")] = 1
        y[2, -1, f("goal")] = -1
        y[3, 2, f("own")] = 0.75
        y[4, 2, f("them")] = 0.75
        ok = swing.clean(y, np.zeros(5))
        np.testing.assert_array_equal(ok, [False, False, False, True, True])
        y[3, 3, f("direct")] = 1
        y[3, 3, f("clean")] = 1
        y[3, 3, f("sustained")] = 1
        y[3, 4, f("direct")] = 1
        grade = swing.targets(y)
        self.assertTrue((grade[:, 0] == 0).all())
        self.assertGreater(grade[3, 3, 0], grade[3, 4, 0])
        r = swing.results(y, np.array([0, 0, 0, 3, 2]), ok)
        self.assertEqual(r["n"], 2)
        self.assertEqual(r["worse"], 1)
        self.assertFalse(swing.passes(r))
        self.assertEqual(r["after"]["clean"], 1)
        self.assertAlmostEqual(r["margin"], -0.4875, places=5)
