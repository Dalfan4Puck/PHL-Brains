import unittest
import numpy as np
from research.duel import peel, peelfit as fit


class ChangeDirection(unittest.TestCase):
    def setUp(self):
        self.o = np.zeros((1, 152), "f")
        self.o[0, 10] = 1
        self.o[0, 14] = 1
        self.o[0, 16] = 1.5
        self.o[0, 17] = 1.5
        self.o[0, 82] = 3.2
        self.o[0, 86] = 1.65
        self.o[0, 87] = 1.0
        self.read = np.zeros((1, 17), "f")
        self.read[0, 1] = 0.9

    def test_half_second_after_take_counts_only_decisions_after_gain(self):
        from research.duel import opportunities

        o = self.o.repeat(30, axis=0)
        belief = self.read.repeat(30, axis=0)
        o[:, 82] = 1.5
        # At tick 10 the command produced the gain. Its result is still unknown.
        belief[4:19, 1] = 0.1
        outcome = opportunities.openings(o, belief, 10, 90)
        self.assertEqual(outcome["samples"], 15)
        self.assertEqual(outcome["near"], 0)
        self.assertEqual(outcome["early"], 0)
        belief[4:19, 1] = 0.8
        result = opportunities.summary([outcome, opportunities.openings(o, belief, 10, 90)])
        self.assertEqual(result, dict(wins=2, early=0, near=1, both=0, seen=1, close=2))
        with self.assertRaises(ValueError):
            opportunities.openings(o, belief, 10, 89)

    def test_ignore_unseen_attacks(self):
        self.assertTrue(peel.eligible(self.o, self.read))
        self.o[0, 86] = 4
        self.assertFalse(peel.eligible(self.o, self.read))
        self.o[0, 86] = 1
        self.read[0, :3] = [0.1, 0.50, 0.4]
        self.assertFalse(peel.eligible(self.o, self.read))

    def test_mirror_skates_only_and_cancel_on_loss(self):
        for hand in (-1, 1):
            self.o[0, 10] = hand
            self.read[0, :3] = [0, 0.95, 0.05]
            turn = peel.Turn(lambda state: 1)
            q = np.zeros((1, 8), "f")
            q[0, 5:] = [2, 40, -20]
            for t in range(5):
                req = q.copy()
                turn.skate(self.o, self.o, self.o, self.read, q, req)
                if t < 3:
                    np.testing.assert_array_equal(req, q)
            self.assertEqual(turn.first[0], 3)
            self.assertEqual(turn.first[1].shape, (peel.INPUT,))
            self.assertAlmostEqual(turn.first[1][131], 0.95)
            self.assertEqual(turn.changes, 2)
            np.testing.assert_array_equal(req[0, :5], [-hand, 1, 1, 0, 0])
            np.testing.assert_array_equal(req[:, 5:], q[:, 5:])
            self.assertFalse(turn.reach(self.o, q, req)[1])
            self.read[0, :3] = [0, 0.19, 0.81]
            req = q.copy()
            turn.skate(self.o, self.o, self.o, self.read, q, req)
            np.testing.assert_array_equal(req, q)
            self.assertEqual(turn.left, 0)

    def test_no_credit_for_a_stick_the_rival_moves_away(self):
        b = np.zeros((60, 10, 48), "f")
        p = np.zeros((60, 6), "f")
        owner = np.zeros(60, "i")
        # Isolate imposed blade positions from the game's representation.
        from unittest.mock import patch

        b[:, 5, 4] = 1
        b[:, 5, 20] = np.linspace(1, 4, len(b))
        with (
            patch.object(peel.g, "blade", side_effect=lambda z: (z[..., 20:23], None)),
            patch.object(peel.g, "body_axes", side_effect=lambda z: (None, np.zeros_like(z[..., :2]))),
        ):
            self.assertEqual(peel.gap_bonus(owner, p, b, 1, 0)[0], 0.0)
            b[:, 5, 20] = 1
            b[:, 0, 4] = np.linspace(0, -2, len(b))
            p[:, 0] = b[:, 0, 4]
            room, _, _, free = peel.gap_bonus(owner, p, b, 1, 0)
            self.assertGreater(room, 0.5)
            self.assertTrue(free)
            owner[16] = -1
            self.assertEqual(peel.gap_bonus(owner, p, b, 1, 0)[0], 0.0)

    def test_reject_a_shortcut_or_a_divergent_approach(self):
        y = np.zeros((12, peel.N + 1, len(peel.FIELDS)), "f")
        i = peel.FIELDS.index
        y[..., i("clock")] = 200
        y[:, 1, i("moving")] = 0.25
        y[:, 1, i("own")] = 0.38
        y[:, 0, i("them")] = 0.42
        y[:, -1] = y[:, 0]
        y[3, -1, i("goal")] = -1
        drift = np.zeros(len(y))
        drift[5] = 0.011
        stable = fit.stable(y, drift)
        np.testing.assert_array_equal(np.flatnonzero(~stable), [3, 5])
        moves = np.ones(len(y), int)
        edits = np.zeros((len(y), peel.N + 1), int)
        edits[:, 1] = 4
        result = fit.report(y, moves, edits, stable)
        self.assertTrue(fit.passes(result))
        self.assertAlmostEqual(result["moving"], 5.0)
        result["after"]["them"] = result["before"]["them"]
        self.assertFalse(fit.passes(result))
        self.assertFalse(fit.passes(dict(n=0)))
        with self.assertRaises(ValueError):
            fit.read({}, dict(practice=dict(partial=True), passed=True))
