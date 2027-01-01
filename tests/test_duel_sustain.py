import copy
import unittest

import numpy as np

from research.duel import sustain, turns


class Sustain(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros((12, turns.N + 1, 2, len(turns.FIELDS)), "f")
        self.changes = np.zeros(self.y.shape[:3], "i1")
        self.col = sustain.COL
        self.y[..., self.col("duration")] = 100
        self.changes[:, 1, :] = 1

    def test_breaking_original_more_costly_than_missing_possible_gain(self):
        y = self.y
        f = self.col("kept")
        y[0, 1, :, f] = 1
        y[1, [0, -1], :, f] = 1
        y[2, 1, 0, f] = 1
        y[3, 0, :, f] = 1
        y[4, 2, :, f] = 1
        plain = sustain.reward(y, self.changes, False)
        raised = sustain.reward(y, self.changes, True)
        self.assertEqual(plain.shape, (12, turns.N, 12))
        self.assertFalse(plain.any())
        np.testing.assert_allclose(raised[:4, 1, 0], [0.46, -0.92, 0.46 * 0.375, -0.46], rtol=1e-6)
        self.assertFalse(raised[:, 0].any())
        self.assertFalse(raised[:, 2:].any())
        self.assertFalse(raised[..., 1:].any())

    def test_controls_are_per_reply_and_per_intervention(self):
        y = self.y
        y[:, 1, 1, self.col("kept")] = 1
        y[:, 1, 0, self.col("goal")] = -1
        self.changes[:, 1, 0] = 0
        r = sustain.reward(y, self.changes, True)
        np.testing.assert_allclose(r[:, 1, 0], np.full(12, 0.46 * 0.375), rtol=1e-6)
        self.assertFalse(r[:, 1, 10].any())
        # Evaluate actual recorded outcomes without censoring unchanged requests.
        a = sustain.report(y, self.changes, np.ones(12, dtype=int), np.arange(12) % 3)
        self.assertEqual(a["original"]["changed"], 0)
        self.assertEqual(a["original"]["after"]["ga"], 12)
        self.assertEqual(a["pursuit"]["gained"], 12)
        self.assertEqual(a["pursuit"]["games"], 3)

    def test_gate_must_pass_against_both_repeats_and_reference_fit(self):
        for k in ("own", "skating"):
            self.y[:, 1, :, self.col(k)] = 0.21
        self.y[:, 1, 1, self.col("kept")] = 1
        games = np.arange(12) % 3
        b = sustain.report(self.y, self.changes, np.zeros(12, dtype=int), games)
        a = sustain.report(self.y, self.changes, np.ones(12, dtype=int), games)
        self.assertEqual(a["pursuit"]["after"]["margin"], 252)
        self.assertTrue(sustain.qualify(a, b))
        self.assertFalse(sustain.qualify(a, a))
        for role in sustain.REPLIES:
            for label in ("before", "repeat"):
                for key in ("margin", "skating", "gf", "kept"):
                    d = copy.deepcopy(a)
                    d[role][label][key] = 500
                    self.assertFalse(sustain.qualify(d, b))
            d = copy.deepcopy(a)
            d[role]["after"]["taken"] = 1
            self.assertFalse(sustain.qualify(d, b))
            d = copy.deepcopy(a)
            d[role]["changed"] = 9
            self.assertFalse(sustain.qualify(d, b))
