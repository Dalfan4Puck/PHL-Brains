"""Single-seat, causal incoming teacher tests. Optional full weights in local/response."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class Advice:
    def __init__(self):
        self.base = SimpleNamespace(who=SimpleNamespace(shifts=0))
        self.reset()

    def reset(self):
        self.proposals = 0
        self.prev = None

    def step(self, obs, roles):
        import numpy as np

        self.seen = obs[0].copy()
        self.proposals += int(obs[0, 23] > 1)
        out = np.zeros((4, 8), "f")
        out[0] = [0, 1, 0, 0, 0, 1, 40, 19]
        return out


def arriving(slot):
    import numpy as np

    s = 1 if slot < 5 else -1
    p = np.zeros((4, 6), "f")
    p[:] = [0.3 * s, 0.08, 2.5 * s, 0, 0, 0]
    b = np.zeros((4, 10, 13), "f")
    b[:, slot, 3] = 5 * s
    b[:, slot, 5] = s
    b[:, slot, 6] = 0.66
    b[:, slot, 7:10] = [-0.25 * s, 0.07, 1.53 * s]
    f = np.zeros((4, 10, 7), "f")
    h, r = np.ones(10, "f"), np.zeros(10, "i")
    r[slot] = 1 if slot % 5 < 2 else 2
    r[5 if s > 0 else 0] = 1
    b[:, 5 if s > 0 else 0, 1] = s * 7
    b[:, 5 if s > 0 else 0, 5] = -s
    return p, b, f, h, r


@unittest.skipUnless(find_spec("numpy"), "Uses NumPy")
class TestTeacher(unittest.TestCase):
    def teacher(self, seat=0, settle=0):
        from research.response.teacher import Incoming

        with patch("research.response.teacher._answers", return_value=[Advice(), Advice()]):
            return Incoming(seat, n=2, settle=settle)

    def test_both_sides_and_defenders(self):
        import numpy as np

        for seat in (0, 1, 2, 3, 5, 6, 7, 8):
            tap = self.teacher(seat)
            p, b, f, h, r = arriving(seat)
            order, speak = tap.begin(0, p, b, f, h, r)
            self.assertTrue(speak)
            self.assertEqual(order.shape, (8,))
            self.assertAlmostEqual(tap.arms[0].seen[16], 2.5, places=3)
            self.assertAlmostEqual(tap.arms[0].seen[82], 7.0, places=3)
            np.testing.assert_array_equal(b, arriving(seat)[1])

    def test_no_cross_talk_or_future_opponent(self):
        import numpy as np

        tap = self.teacher()
        p, b, f, h, r = arriving(0)
        with self.assertRaises(ValueError):
            tap.step(0, p[0], b[0], f[0])
        tap.begin(0, p, b, f, h, r)
        b[:, 5, 1] = 1
        tap.begin(1, p, b, f, h, r)
        aim = np.zeros((10, 2), "f")
        aim[0] = [44, -6]
        u, yes = tap.step(0, p[-1], b[-1], f[-1], aim)
        self.assertTrue(yes)
        self.assertTrue(np.isfinite(u).all())
        self.assertAlmostEqual(tap.arms[0].seen[82], 7.0, places=3)
        self.assertAlmostEqual(tap.arms[1].seen[82], 1.0, places=3)
        np.testing.assert_array_equal(tap.arms[0].prev, [0, 44, -6])
        self.assertEqual(tap.state[1]["k"], 0)

    def test_silent_when_far_fallen_held_or_absent(self):
        tap = self.teacher()
        for index in range(4):
            p, b, f, h, r = arriving(0)
            if index == 0:
                p[:, 2] = 17
            elif index == 1:
                f[:, 0, 3] = 1
            elif index == 2:
                p[:, :3] = b[:, 0, 7:10]
            else:
                r[0] = 0
            order, yes = tap.begin(0, p, b, f, h, r)
            self.assertFalse(yes)
            self.assertFalse(order.any())
        with self.assertRaises(ValueError):
            tap.begin(0, p[:1], b, f, h, r)
        with self.assertRaises(IndexError):
            tap.begin(-1, p, b, f, h, r)
        with self.assertRaises(ValueError):
            self.teacher(4)

    def test_lesson_can_finish_only_a_live_offer(self):
        for settle in (-1, 31, 1.5):
            with self.assertRaises(ValueError):
                self.teacher(settle=settle)
        p, b, f, h, r = arriving(0)
        tap = self.teacher(settle=2)
        self.assertTrue(tap.begin(0, p, b, f, h, r)[1])
        p[:, :3] = b[:, 0, 7:10]
        p[:, 5] = b[:, 0, 3]  # Carry it at the player's speed. No new approach.
        self.assertFalse(tap.begin(1, p, b, f, h, r)[1])
        self.assertEqual([tap.step(0, p[-1], b[-1], f[-1])[1] for _ in range(3)], [True, True, False])
        self.assertFalse(tap.step(1, p[-1], b[-1], f[-1])[1])
        tap.begin(0, *arriving(0))
        f[-1, 0, 3] = 1
        self.assertFalse(tap.step(0, p[-1], b[-1], f[-1])[1])
        f[-1, 0, 3] = 0
        self.assertFalse(tap.step(0, p[-1], b[-1], f[-1])[1])

    @unittest.skipUnless(find_spec("torch") and Path("local/response/meet1.npz").exists(), "Needs inference weights")
    def test_real_pupil_repeats(self):
        import numpy as np
        import torch

        from research.response.teacher import Incoming

        torch.set_num_threads(1)
        tap = Incoming(2)
        a, first = tap.begin(0, *arriving(2))
        b, second = tap.begin(0, *arriving(2))
        self.assertTrue(first and second)
        np.testing.assert_array_equal(a, b)
