import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires torch and NumPy") from exc
from research.duel import escape, stridechoice, avoid, turns, stride
from tests.test_escape import scene


def rush(hand=1):
    o, b = scene()
    o[0, 10] = hand
    o[0, 17] = 4.0
    o[0, 16] = -4.0
    o[0, 4] = -3
    o[0, 29] = 2.3
    o[0, 81] = -1
    o[0, 82] = 1.1
    o[0, 85] = -6
    b[0, :3] = [0.17, 0.1, 0.73]
    return o, b


class Check(unittest.TestCase):
    def test_before_the_rush(self):
        for hand in (-1, 1):
            o, b = rush(hand)
            check = stridechoice.Step(lambda v: (1, 0.9), once=True)
            bot = escape.Options(check=check)
            for _ in range(3):
                u = np.zeros((4, 8), "f")
                bot.act(o, o, o, b, u)
                self.assertIsNone(check.first)
            bot.act(o, o, o, b, u)
            self.assertEqual(check.first[0], 3)
            self.assertEqual(len(check.first[1]), 141)
            np.testing.assert_array_equal(u[0], [-hand, 1, 1, 0, 0, 0, 0, 0])
            self.assertFalse(u[1:].any())
            self.assertEqual(check.changes, 1)
            old = b.copy()
            old[0, :3] = [0.04, 0.82, 0.14]
            u *= 0
            bot.act(o, o, o, old, u)
            self.assertFalse(u.any())
            for _ in range(23):
                bot.act(o, o, o, b, u)
            self.assertFalse(u.any())
            bot.reset()
            self.assertIsNone(check.first)
            self.assertEqual(check.changes, 0)

    def test_shoulder_and_velocity(self):
        o, b = rush()
        self.assertTrue(stridechoice.rush(o, b))
        for k, v in [(17, 1.9), (18, 0.55), (29, 0.25), (85, 1), (81, 3), (9, 1)]:
            d = o.copy()
            d[0, k] = v
            self.assertFalse(stridechoice.rush(d, b))
        b[0, 2] = 0.49
        self.assertFalse(stridechoice.rush(o, b))
        o, b = rush()
        x = escape.readout(o, o, o, b, np.zeros((4, 8), "f"))
        model = stride.Stride().eval()
        z = torch.tensor(x[None])
        v, a = avoid.project(z, model, True)
        self.assertTrue(torch.isfinite(a).all())
        self.assertEqual(a.shape[1], turns.N)
        s, c = avoid.project(z, model)
        self.assertTrue(torch.equal(s, v))
        self.assertFalse(torch.equal(a, c))

    def test_takeaway_or_clear_not_a_bump(self):
        names = stridechoice.FIELDS
        self.assertEqual(len(names), len(set(names)))
        f = names.index
        y = np.zeros((13, turns.N + 1, len(names)), "f")
        y[:, :, f("clock")] = 150
        y[:, 1, f("direct")] = 1
        y[:, 2, f("direct")] = y[:, 2, f("lateClear")] = 1
        y[:, 3, f("direct")] = y[:, 3, f("clean")] = y[:, 3, f("emergency")] = 1
        y[:, 3, f("own")] = 0.70
        y[:, 3, f("endedWith")] = 1
        y[:, :, f("breakaway")] = 0.45
        y[:, 3, f("breakaway")] = 0.10
        y[:, 4, f("direct")] = 1
        y[:, 4, f("goal")] = -1
        v = stridechoice.targets(y)
        self.assertTrue((v[:, 0] == 0).all())
        self.assertGreater(v[0, 3, 0], v[0, 2, 0])
        self.assertGreater(v[0, 2, 0], v[0, 1, 0])
        self.assertLess(v[0, 4, 0], v[0, 0, 0])
        r = stridechoice.results(y, np.full(len(y), 3), np.ones(len(y), bool))
        self.assertTrue(stridechoice.qualifies(r))
        r["after"]["goal"] -= 1
        self.assertFalse(stridechoice.qualifies(r))
