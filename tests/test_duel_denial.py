import unittest
import numpy as np
from research.duel import denial as d, swing


class Denial(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros((5, d.N + 1, len(d.FIELDS)), dtype="f")
        self.y[:, :, d.FIELDS.index("clock")] = 140
        self.move = np.ones(len(self.y), int)
        self.use = np.ones(len(self.y), bool)
        self.changed = np.zeros((len(self.y), d.N + 1), int)
        self.changed[:, 1] = 2

    def test_recovery_outranks_a_clear_and_returning_the_puck_costs(self):
        y = self.y[:, 1]
        y[1:, d.FIELDS.index("earlyHit")] = 1
        y[1:, d.FIELDS.index("denialTicks")] = [15, 100, 100, 100]
        y[2:, d.FIELDS.index("deniedFull")] = 1
        y[3, d.FIELDS.index("clearedFull")] = 1
        y[4, d.FIELDS.index("wonFull")] = 1
        v = d.grade(y)[:, 0]
        self.assertTrue(v[1] < v[0] < v[2] < v[3] < v[4])
        y[3, d.FIELDS.index("goal")] = -1
        self.assertLess(d.grade(y)[3, 0], v[0])
        t = swing.targets(self.y, d.grade)
        self.assertEqual(t.shape, (5, d.N, 10))
        self.assertFalse(t[:, 0].any())
        self.assertTrue((t[:, 1, 0] == d.grade(y)[:, 0]).all())

    def test_motion_is_credited_only_after_stability_checks(self):
        for name in d.FLAGS:
            with self.subTest(name=name):
                y = self.y.copy()
                y[0, -1, d.FIELDS.index(name)] = 1
                y[1, -1, d.FIELDS.index("own")] = 0.081
                y[2, 1, d.FIELDS.index("deniedFull")] = 1
                keep = d.clean(y, np.array([0, 0, 0.01, 0.011, 0.001]))
                np.testing.assert_array_equal(keep, [False, False, True, False, True])
        with self.assertRaises(ValueError):
            d.clean(y[:, :-1], np.zeros(5))

    def test_whole_games_apart_and_no_inspected_case(self):
        route = np.array([[7, 484], [5, 200], [35, 401], [5, 65], [14, 180]])
        fit, held = d.partitions(route)
        np.testing.assert_array_equal(fit, [0, 1, 0, 1, 0])
        np.testing.assert_array_equal(held, [0, 0, 1, 0, 1])
        self.assertFalse((fit & held).any())

    def test_control_not_cancelled_by_a_goal_at_the_other_end(self):
        self.y[0, 1, d.FIELDS.index("deniedFull")] = 1
        self.y[1, 1, d.FIELDS.index("goal")] = -1
        self.y[2, 1, d.FIELDS.index("goal")] = 1
        self.y[3, 1, d.FIELDS.index("own")] = 0.25
        r = d.summary(self.y, self.move, self.changed, self.use)
        self.assertEqual((r["after"]["ga"], r["after"]["gf"]), (1, 1))
        self.assertEqual((r["active"], r["commands"], r["gains"]), (5, 10, 1))
        self.assertAlmostEqual(r["margin"], 0.35)
        self.assertFalse(d.passed(r))
        r.update(active=11, n=15, reward=1.0)
        self.assertFalse(d.passed(r))
        r["after"]["ga"] = 0
        self.assertTrue(d.passed(r))
        for key in ("wonFull", "clean"):
            r["before"][key] = 1
            self.assertFalse(d.passed(r))
            r["before"][key] = 0
        r["margin"] = -0.01
        self.assertFalse(d.passed(r))
        self.assertFalse(d.passed({"n": 0}))

    def test_no_equipping_incomplete_training(self):
        for cfg in ({"passed": False}, {"passed": True, "practice": {"partial": True}}):
            with self.assertRaises(ValueError):
                d.read({}, cfg)
