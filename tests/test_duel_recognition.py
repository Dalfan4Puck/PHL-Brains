"""A turn can only read ticks that have already happened."""

import unittest
from research.duel import readingtrial
import numpy as np
from research.duel import recognition as r, replyclock, strikepath


class TestRecognition(unittest.TestCase):
    def test_available_before_loss(self):
        starts = replyclock.clock(20)[:-1]
        self.assertEqual(r.lead(starts, 30, 15, 0), 9)
        self.assertEqual(r.lead(starts, 30, 15, 8), 6)
        self.assertIsNone(r.lead(starts, 30, 10, 8))
        self.assertIsNone(r.lead(starts, 3, 3, 4))

    def test_sides(self):
        rng = np.random.default_rng(13)
        o = rng.normal(0, 1, (308, 152)).astype("f")
        p = rng.dirichlet([0.25, 0.3, 0.4], len(o))
        p[0] = [0, 0.5, 0.5]
        o[0] = 0
        for i, name in enumerate(("carrier", "defender"), start=1):
            a = r.exposure(o)[i - 1] & r.selected(p, i)
            b = [strikepath.role(v[None], k[None]) == name for v, k in zip(o, p, strict=True)]
            np.testing.assert_equal(a, b)

    def test_one_observation_only(self):
        op = readingtrial.Single(1)
        beliefs = np.array([[0.77, 0.18, 0.05, 12, 13]])
        second = np.array([[0.03, 0.96, 0.01]])
        for _ in range(2):
            op.reset()
            for k in range(5):
                z = op.consult(None, None, None, beliefs, second, None)
                np.testing.assert_equal(z, second if k == 1 else beliefs[:, :3])
                self.assertEqual(op.output[3], float(k == 1))
                self.assertEqual(len(op.reads), k + 1)
            self.assertEqual(np.array(op.reads).shape, (5, 2, 3))

    def test_false_alarm_is_not_a_fix(self):
        y = np.array([1, 2, 0, 1, 2])
        old = np.eye(3)[[0, 1, 0, 1, 1]]
        new = np.eye(3)[[1, 1, 1, 2, 2]]
        report = r.summarize(y, old, new, np.array([True] * 4 + [False]), 1)
        self.assertEqual(report["held"], 2)
        self.assertEqual((report["lost"], report["fixed"]), (1, 1))
        self.assertEqual((report["oldFalse"], report["newFalse"]), (1, 2))
        self.assertEqual(report["falseWhileRival"], [1, 1])
