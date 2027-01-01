import unittest
from unittest.mock import patch

import numpy as np
import torch

from research.duel import goalstep, steering


def example():
    o = np.zeros((1, 152), "f")
    o[0, 10] = 1
    o[0, 33:35] = [0, 13]
    o[0, 80:82] = [4, 0.7]
    o[0, 82] = 4.06
    return o


class Forecast:
    def __call__(self, x, role, seen):
        # A clear preference for the outside turn, driven by sight of the other player.
        y = torch.zeros((len(x), 3, 3))
        y[:, :, 2] = seen * 5
        y[:, :, 1] = (1 - seen) * 5
        return y


class Angles(unittest.TestCase):
    def test_depth_is_projected_toward_goal_and_corrects_the_delay(self):
        o = example()
        o[0, 80:82] = [0, 0.52]
        self.assertLess(goalstep.depth(o[0]), 0.65)
        o[0, 85] = 2
        self.assertGreater(goalstep.depth(o[0]), 0.65)
        for i in (33, 80, 84):
            o[0, i : i + 2] *= -1
        self.assertAlmostEqual(goalstep.depth(o[0]), 0.72, places=5)
        o[0, 80:82] = o[0, 33:35]
        o[0, 85] = 0
        self.assertEqual(goalstep.depth(o[0]), 0)

    def test_keep_the_original_neural_chase_while_beaten(self):
        o = example()
        o[0, 81] = 3.1
        belief = np.array([[0.1, 0.1, 0.8]], "f")
        for inside in [False, True]:
            model = steering.Challenge([(Forecast(), 0.0, 1.0)], inside=inside)
            order = np.array([[0, 1, 1, 0, 0, 2, 3, -1]], "f")
            keep = order.copy()
            with patch.object(steering.separation, "inputs", return_value=np.zeros((1, 1), "f")):

                def step():
                    return model.act(o, o, o, belief, order)[-1]

                self.assertFalse(step())
                self.assertEqual(step(), not inside)
                self.assertEqual(order[0, 0], 0 if inside else 1)
                # Regaining the inside line immediately permits a turn.
                order[:] = keep
                o[0, 81] = -0.4
                self.assertTrue(step())
                self.assertEqual(order[0, 0], 1)
                np.testing.assert_array_equal(order[:, 1:], keep[:, 1:])
                o[0, 81] = 3.1

    def test_needs_forecast(self):
        for spec in ({"inside": True}, {"check": [], "inside": "false"}):
            with self.assertRaises(ValueError):
                steering.read({}, spec)

    def test_mismatches_and_no_change_kept_separate(self):
        log = dict(
            pair="p", opening="r", carrier="0", early="1", earliestDifferentCommand="", identical="0"
        )

        def group():
            return goalstep.locate(None, log, "", "", dict(opening="r", carrier=0))[0]

        self.assertEqual(group(), "early")
        log["early"] = "0"
        with self.assertRaises(ValueError):
            group()
        log["identical"] = "1"
        self.assertEqual(group(), "same")
        log.update(earliestDifferentCommand="1", changedSeats="0", earliestPossibleTick="3")
        with self.assertRaises(ValueError):
            group()
