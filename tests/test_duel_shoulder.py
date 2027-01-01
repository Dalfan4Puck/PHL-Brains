"""A carrier has only the ordinary observations and can decline both changes."""

import unittest
from unittest.mock import patch
import numpy as np

from research.duel import shoulder as s, stepplay, afterstroke


class ShoulderTests(unittest.TestCase):
    def setUp(self):
        self.o = np.zeros((1, 152), "f")
        self.o[0, 10] = -1
        self.prior = np.zeros((1, 8), "f")
        self.action = self.prior.copy()
        self.action[0, :5] = [0, 1, 1, 0, 0]
        self.belief = np.zeros((1, 12), "f")
        self.reading = np.array([[0.04, 0.90, 0.06]], "f")
        self.forecast = np.zeros((1, 3, 2), "f"), np.zeros((1, 3), "f")

    def test_same_defenders_as_exchange(self):
        from research.duel import shoulderfit, recount

        self.assertEqual(shoulderfit.stamp("pursuit")[2:4], recount.EXCHANGE["exchangeQ"])
        self.assertEqual(shoulderfit.stamp("pursuit")[3], recount.ANGLECUT)
        self.assertEqual(shoulderfit.stamp("seize")[2:4], recount.EXCHANGE["exchangeAJ"])
        self.assertEqual(shoulderfit.stamp("seize")[3], recount.SEIZE)
        with self.assertRaises(ValueError):
            shoulderfit.stamp("other")

    def test_match_command(self):
        r = np.zeros((4, 93), "f")
        r[2, 89:] = [-6, 0.05, 6, 1]
        self.assertEqual(afterstroke.selected(r, 2, follow=True)["action"], 6)
        with self.assertRaises(ValueError):
            afterstroke.selected(r, 2)
        for wrist in [[-6, 0.05, 7, 1], [-21, 0.05, 3, 1], [-1, 0.05, 1, 0]]:
            r[2, 89:] = wrist
            with self.assertRaises(ValueError):
                afterstroke.selected(r, 2, follow=True)

    def test_actions_and_clock(self):
        self.assertEqual(stepplay.ACTIONS.tolist(), [list(q) for q in s.PAIRS] + [[0, 0]])
        self.assertEqual(len(set(s.PAIRS)), 9)
        for i in range(3):
            self.assertFalse(s.eligible(i, self.o, self.reading))
        self.assertTrue(s.eligible(3, self.o, self.reading))
        self.assertFalse(s.eligible(3, self.o, self.reading[:, [0, 2, 1]]))
        self.o[0, 29] = 2
        self.assertTrue(s.lost(self.o, self.reading))

    def test_hand_coordinates(self):
        with patch.object(s.escape, "readout", return_value=np.zeros(141)):
            tips, risk = self.forecast
            tips[0, 2, 0] = 0.67

            def read():
                return s.read(
                    self.o,
                    self.o,
                    self.o,
                    self.belief,
                    self.prior,
                    self.action,
                    self.reading,
                    tips[0],
                    risk[0],
                    self.prior[0, 5:],
                )

            x = read()
            self.assertEqual(len(x), s.INPUTS)
            self.o[0, 10] *= -1
            tips[0, :, 0] *= -1
            np.testing.assert_array_equal(x, read())
            self.prior[0, 5] = np.nan
            with self.assertRaises(ValueError):
                read()

    def test_decline_turn_and_turnover(self):
        with (
            patch.object(s.observer, "Tracker") as tracker,
            patch.object(s.tipcast, "predict", return_value=self.forecast),
            patch.object(s, "read", return_value=np.zeros(s.INPUTS)),
        ):
            for key in [0, 3, 6]:
                tracker.return_value.step.return_value = self.reading
                p = s.Protect((None, None, None), choose=lambda x: (key, 0.1), once=True)

                def tick():
                    u = self.action.copy()
                    p.skate(self.o, self.o, self.o, self.belief, self.prior, u)
                    out, altered = p.reach(self.o, self.prior, u)
                    self.assertFalse(altered)
                    np.testing.assert_array_equal(out[:, 1:], self.action[:, 1:])
                    return out[0, 0]

                self.assertEqual([tick() for _ in range(3)], [0] * 3)
                self.assertEqual(tick(), -s.PAIRS[key][0])
                self.assertEqual(p.first[0], 3)
                tracker.return_value.step.return_value = self.reading[:, [0, 2, 1]]
                self.assertEqual(tick(), 0)
                self.assertEqual(p.edits.tolist(), [int(key != 0), 0])
                p.reset()
                self.assertIsNone(p.first)
                self.assertFalse(p.edits.any())

    def test_pull_keeps_current_step(self):
        with (
            patch.object(s.observer, "Tracker") as tracker,
            patch.object(s.tipcast, "predict", return_value=self.forecast),
            patch.object(s, "read", return_value=np.zeros(s.INPUTS)),
            patch.object(s.encounter, "options") as choose,
        ):
            tracker.return_value.step.return_value = self.reading
            p = s.Protect((None, None, None), choose=lambda x: (8, 0.2), once=True)
            p.time = 3
            u = self.action.copy()
            p.skate(self.o, self.o, self.o, self.belief, self.prior, u)
            self.assertEqual(u[0, 0], -1)
            aim = np.repeat(u, 3, axis=0)
            aim[2, 7] = 1.25
            choose.return_value.aims = aim
            choose.return_value.direction = np.ones((2, 2), "f")
            out, changed = p.reach(self.o, self.prior, u)
            self.assertTrue(changed)
            np.testing.assert_array_equal(out[0], aim[2])
            self.assertEqual(p.edits.tolist(), [1, 1])
            self.assertFalse(p.reach(self.o, self.prior, u)[1])
