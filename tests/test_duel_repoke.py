import unittest
import numpy as np
from research.duel import denial, repoke


class Continuations(unittest.TestCase):
    def setUp(self):
        self.data = np.zeros((12, repoke.N + 1, len(repoke.FIELDS)), dtype="f")
        self.data[..., repoke.FIELDS.index("clock")] = 400
        self.choices = np.ones(12, int)
        self.edits = np.zeros(self.data.shape[:2], int)
        self.edits[:, 1] = 3

    def test_race_requires_fifty_ticks_and_counts_the_return(self):
        mine = np.zeros(411, bool)
        rival = np.zeros_like(mine)
        hits = [{"tick": 15}, {"tick": 97}]
        for start, end, want in ((15, 65, True), (33, 82, False), (265, 315, True), (266, 316, False)):
            mine[:] = False
            mine[start:end] = True
            self.assertEqual(repoke.race(mine, rival, hits, 10), (True, want, False))
        mine[132:195] = True
        rival[51:66] = True
        self.assertEqual(repoke.race(mine, rival, hits, 10), (True, True, True))
        self.assertEqual(repoke.race(mine, rival, hits, 16), (False, False, False))

    def test_wrist_label_requires_a_stable_early_and_late_repeat(self):
        y = self.data
        for n, field, value in (
            (0, "own", 0.075),
            (1, "them", 0.08),
            (2, "earlyThem", 0.09),
            (3, "goal", 1),
            (4, "earlyDirect", 1),
            (5, "earlyGoal", -1),
            (6, "deniedFull", 1),
        ):
            y[n, 0, repoke.FIELDS.index(field)] = value
        expected = np.ones(len(y), bool)
        expected[1:7] = False
        np.testing.assert_array_equal(denial.repeat_long(y, np.zeros(len(y))), expected)
        self.assertFalse(denial.repeat_long(y, np.full(len(y), 0.011)).any())

    def test_take_it_in_open_ice_or_save_a_goal(self):
        y = self.data[:, 1]
        loc = repoke.FIELDS.index
        y[1:4, loc("deniedFull")] = 1
        y[1:4, loc("clearedFull")] = 1
        y[2:4, loc("nearRisk")] = 1
        y[3, loc("goal")] = -1
        y[4, loc("comeback")] = 1
        y[4, loc("recovered")] = 1
        y[4, loc("own")] = 0.54
        y[4, loc("laterOwn")] = 190
        y[5, loc("earlyHit")] = 1
        scores = denial.finish(y)
        self.assertTrue(scores[4, 0] > scores[2, 0] > scores[1, 0] > scores[0, 0] > scores[3, 0])
        self.assertAlmostEqual(scores[4, 2], 1.9, places=4)
        self.assertEqual(scores[0, 0], scores[5, 0])

    def test_require_late_control_and_no_dropped_stop(self):
        y = self.data
        i = repoke.FIELDS.index
        y[:, 1, i("own")] = 0.25

        def report():
            return denial.long_summary(y, self.choices, self.edits, np.ones(12, bool))

        self.assertFalse(denial.long_passed(report()))
        y[:, 1, i("laterOwn")] = 70
        result = report()
        self.assertTrue(denial.long_passed(result))
        self.assertEqual(result["after"]["earlyOwn"], 3.6)
        y[0, 0, i("deniedFull")] = 1
        self.assertFalse(denial.long_passed(report()))
        y[0, 1, i("deniedFull")] = 1
        y[1, 1, i("goal")] = -1
        self.assertFalse(denial.long_passed(report()))
