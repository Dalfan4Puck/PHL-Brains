"""The shooter can use the wrist only. The game decides whether a puck was shot."""

from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and torch") from exc

from research.duel import rounds, shooter
from research.mentor import student


class Release(unittest.TestCase):
    def setUp(self):
        self.bot = shooter.Release(SimpleNamespace(base=SimpleNamespace(nets=None)))
        self.seen = []

        def offer(x, old):
            self.seen.append((x, old))
            self.bot.offers.append({"finish": 0.19})
            return 1, np.tile([4, 79, 92], (8, 1))

        self.bot.offer = offer
        self.one = np.zeros((1, 152), "f")
        self.one[0, 13:15] = [-0.6, 0.8]
        self.o = self.one.copy()
        self.o[0, 13:15] = [0, 1]
        self.prior = np.array([[1, -1, 0, 1, 0, -4, -25, -92]], "f")
        self.order = np.array([[-1, 1, 1, 0, 0, 1, 30, 11]], "f")

    def test_applied_pose_and_rotation_and_clock(self):
        old = self.prior.copy()
        for tick in range(14):
            move = self.bot.act(self.o, self.one, old, self.order)
            looked, chance, phase, changed = self.bot.output
            self.assertEqual((looked, phase), (int(tick == 0), tick + 1))
            self.assertEqual(chance, 0.19)
            self.assertEqual(changed, not np.array_equal(move, self.order))
            np.testing.assert_array_equal(move[0, :5], self.order[0, :5])
            self.assertTrue((abs(move[0, 5:] - old[0, 5:]) <= student.LIMIT).all())
            self.assertTrue((move[0, 5:] <= student.HI).all())
            self.assertTrue((move[0, 5:] >= student.LO).all())
            old = move
        self.assertEqual(len(self.seen), 1)
        x, state = self.seen[0]
        self.assertEqual(x["base.pitch"], 30)
        self.assertEqual(x["attack_right"], 0)
        np.testing.assert_allclose(state[:2], self.one[0, 13:15])
        np.testing.assert_array_equal([state[7], state[3], state[4]], self.prior[0, 5:8])
        self.assertIs(self.bot.act(self.o, self.one, old, self.order), self.order)
        self.assertEqual(self.bot.output[-1], 0)
        self.bot.reset()
        self.assertEqual(self.bot.offers, [])
        self.assertEqual(self.bot.age, 0)

    def test_fall_interrupts_release(self):
        self.bot.act(self.o, self.one, self.prior, self.order)
        self.o[0, shooter.FIELDS.index("fallen")] = 1
        self.assertIs(self.bot.act(self.o, self.one, self.prior, self.order), self.order)
        self.assertEqual(self.bot.output[-2:], [0, 0])
        self.assertLess(self.bot.age, 0)

    def test_unknown_weights_and_clock(self):
        with self.assertRaises(ValueError):
            shooter.read(dict(shooter.manifest(), power="changed"))
        self.bot.offer = lambda x, old: (0, None)
        with self.assertRaises(ValueError):
            self.bot.act(self.o, self.one, self.prior, self.order)

    def test_only_an_actual_input_can_explain_a_different_tape(self):
        log = np.zeros((8, 105))
        log[1, 101] = 1
        log[3:7, 104] = 1
        note = dict(change=True, decision=2)
        report = rounds.decisions(log, note)
        self.assertTrue(note["early"])
        self.assertEqual((report["first"], report["shooting"]), (3, 4))
        self.assertNotIn("shooting", rounds.decisions(log[:, :101], note))
