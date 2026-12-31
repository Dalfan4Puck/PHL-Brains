"""A still carry or an uncontrolled chip cannot stand in for a protected move."""

import unittest

try:
    import torch  # noqa: F401
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and torch") from exc

from research.duel import guard, swing, hands
from tests.test_wrist_choices import agent, start


def play():
    own = np.ones(80, bool)
    body = np.zeros((80, 2), "f")
    face = np.tile(np.eye(2), (80, 1, 1))
    puck = body.copy()
    puck[:, 0] = 1
    tip = puck.copy()
    other = body.copy()
    taps = np.zeros(80, bool)
    taps[6] = True
    return own, body, face, puck, tip, other, taps


class Protect(unittest.TestCase):
    def test_change_is_relative_to_body_and_requires_new_contact(self):
        own, body, face, disk, tip, other, taps = rows = play()
        for q in disk, tip, body:
            q[26:, 0] += 0.34
        ordinary = guard.pull(2, *rows)
        self.assertTrue(ordinary[4])
        self.assertFalse(ordinary[7])
        self.assertAlmostEqual(ordinary[5], 0, places=6)
        body[26:, 0] = 0
        self.assertTrue(guard.pull(2, *rows)[7])
        tip[26:, 0] = 1.18
        self.assertFalse(guard.pull(2, *rows)[7])
        tip[26:, 0] = 1.4
        taps[:] = False
        taps[1] = True
        taps[27] = True
        self.assertFalse(guard.pull(2, *rows)[7])
        taps[26] = True
        self.assertTrue(guard.pull(2, *rows)[7])
        other[:, 0] = -2
        self.assertFalse(guard.pull(2, *rows)[7])
        with self.assertRaises(ValueError):
            guard.pull(0, *rows)

    def test_losing_it_and_short_clock(self):
        own, body, face, disk, tip, other, taps = rows = play()
        tip[26:, 0] = disk[26:, 0] = 1.5
        own[51] = False
        self.assertEqual(guard.pull(2, *rows)[:3], [True, True, False])
        own[26] = False
        self.assertEqual(guard.pull(2, *rows)[:3], [True, False, False])
        self.assertFalse(guard.pull(2, *rows)[7])
        self.assertEqual(guard.pull(26, *rows)[:3], [True, False, False])
        self.assertEqual(guard.pull(27, *rows)[:3], [False, False, False])
        self.assertEqual(guard.pull(70, *rows)[:3], [True, False, False])

    def test_pressure_selection_uses_own_belief(self):
        o, b, u = start()
        bot = agent(None)
        for p in (0.45, 0.8, 0.18):
            b[0, :3] = [0.07, p, 0.93 - p]
            for _ in range(6):
                bot.act(o, o, o, b, u, u)
            x = bot.current.state
            self.assertAlmostEqual(x[1], p, places=5)
            self.assertEqual(guard.active(x), p > 0.53)

    def test_values_and_gates(self):
        names = swing.NAMES + guard.EXTRA
        self.assertEqual(len(names), len(set(names)))
        ix = names.index
        y = np.zeros((12, hands.N + 1, len(names)), "f")
        y[:, :, ix("clock")] = 130
        y[:, 1, ix("touched")] = 1
        y[:, 2, ix("handExit")] = 1
        y[:, 2, ix("kept25")] = 1
        y[:, 2, ix("own")] = 0.6
        y[:, 2, ix("moving")] = 0.5
        y[:, 3, ix("rivalHit")] = 1
        y[:, 4, ix("rivalHit")] = 1
        y[:, 4, ix("rivalStrip")] = 1

        def score(a):
            return guard.hints(a, names)

        v = swing.targets(y, score)[0, :, 0]
        self.assertEqual(v[1], 0)
        self.assertGreater(v[2], v[0])
        self.assertGreater(v[0], v[3])
        self.assertGreater(v[3], v[4])
        check = np.ones(len(y), bool)
        r = swing.results(y, np.full(len(y), 2), check, names, score)
        self.assertAlmostEqual(r["margin"], 0.78, places=5)
        self.assertTrue(guard.passes(r))
        r["after"]["goal"] = -1
        self.assertFalse(guard.passes(r))
        r["after"]["goal"] = 0
        r["after"]["reversals"] = 2
        self.assertFalse(guard.passes(r))
