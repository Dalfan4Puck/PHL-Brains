"""Check the lead before a real interruption, independent of the outcome."""

import unittest
import numpy as np
import torch
from research.duel import pressureclock as pc, shoulderfit as fit, stepplay as trial


class PressureTest(unittest.TestCase):
    def test_opposing_runs_only(self):
        o = np.zeros((10, 152), "f")
        o[:, 10] = 1
        read = np.zeros((10, 93), "f")
        read[:, 2] = 0.8
        hit = [dict(tick=17, beaten=True, held=True)]
        row = pc.plays(read, o, [(0, 17), (18, 25)], hit, False)
        self.assertEqual(len(row), 1)
        self.assertEqual(row[0]["possible"], 0)
        self.assertEqual(row[0]["close"], 14)
        self.assertTrue(row[0]["direct"])
        self.assertIn("pace", row[0]["blocked"])
        o[:, 81] = 0.25
        o[:, 34] = 15.0
        o[:, 85] = 4.0
        read[1, 89:] = [-2, 0.2, 1, 1]
        row = pc.plays(read, o, [(0, 17)], hit, True)
        self.assertEqual(row[0]["possible"], 14)
        self.assertEqual(row[0]["edit"], 14)
        stats = pc.summary(row)
        self.assertEqual(stats["changedClean"], 1)
        self.assertEqual(stats["earlyBeaten"], 1)

    def test_does_not_see_future(self):
        o = np.zeros((10, 152), "f")
        read = np.zeros((10, 93), "f")
        o[:5, 9] = 1
        self.assertFalse(pc.plays(read, o, [(0, 17)], [], False))
        o[4, 9] = 0
        item = pc.plays(read, o, [(0, 17)], [], False)
        self.assertEqual(item[0]["close"], 4)
        self.assertEqual(pc.summary(item)["closeEarly"], 0)

    def test_same_move_in_different_stances(self):
        x = np.zeros((2, 159), "f")
        x[0, 125] = 1
        k = fit.action_features(x)
        self.assertEqual(k.shape, (2, 9, 16))
        self.assertEqual(k[0, 6, -1], 0)
        self.assertEqual(k[0, 3, -1], 2)
        self.assertEqual(k[1, 6, -1], 1)
        self.assertEqual(k[0, 1, -1], 0)

    def test_repeats_and_counterfactual(self):
        y = np.zeros((5, 10, len(trial.FIELDS)), "f")
        col = trial.FIELDS.index
        y[:, :, col("clock")] = 150
        y[1, -1, col("current")] = 9
        y[2, 2, col("owner")] = 1
        y[3, -1, col("goal")] = 1
        y[4, -1, col("own")] = 0.11
        ok = fit.stable(y, np.zeros(5))
        self.assertEqual(ok.tolist(), [True, False, False, False, False])
        y[0, 1, col("current")] = 70
        y[0, 2, col("firstLoss")] = 1
        ch = np.zeros((5, 10, 2), "i4")
        self.assertFalse(fit.labels(y, ch).any())
        ch[0, 1:3, 1] = 1
        value = fit.labels(y, ch)
        self.assertGreater(value[0, 1, 0], 0)
        self.assertLess(value[0, 2, 0], 0)
        self.assertTrue(np.isfinite(value).all())

    def test_step_and_pull_masks(self):
        est = torch.zeros(2, 3, 9, 10)
        est[:, :, 1, 0] = 1
        est[:, :, 3, 0] = 2
        est[:, :, 8, 0] = 3
        for kind, want in zip(fit.ARMS, [8, 3, 1]):
            self.assertTrue((fit.choices(est, kind) == want).all())
        self.assertFalse(fit.choices(est * 0, "both").any())
