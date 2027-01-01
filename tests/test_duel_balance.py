"""A decision about the next stride may only see completed reads."""

import unittest
import numpy as np
from research.duel import balance, nexttouch, readiness, replyclock
from research.mentor import student


class TestReadiness(unittest.TestCase):
    def test_own_before_full_window(self):
        at = int(replyclock.clock(10)[-1])
        self.assertIsNone(readiness.grip([[0, 100]], 10, at + 49))
        self.assertEqual(readiness.grip([[at, at + 50]], 10, 100), {"had": 0, "stable": 0, "kept": 0})
        self.assertEqual(
            readiness.grip([[at - 1, at + 50]], 10, 100), {"had": 1, "stable": 1, "kept": 50}
        )
        self.assertEqual(
            readiness.grip([[at - 1, at + 6], [at + 8, at + 50]], 10, 100),
            {"had": 1, "stable": 0, "kept": 6},
        )
        r = readiness.grip([[at - 1, at + 3], [at + 4, at + 50]], 10, 100)
        self.assertEqual(r["kept"], 3)

    def test_first_proposal(self):
        x = np.zeros((8, 4))
        x[2:6, 0] = 2
        x[2:6, 2] = np.arange(1, 5)
        self.assertEqual(readiness.first(x, 4), 2)
        self.assertIsNone(readiness.first(x, 0))
        x[3, 2] = 1
        self.assertIsNone(readiness.first(x, 4))
        with self.assertRaises(ValueError):
            readiness.first(x, -1)

    def test_prior_belongs_to_the_skater(self):
        w = nexttouch.Wrist(122).eval()
        model = (w, np.zeros(122, "f"), np.ones(122, "f"))

        def carry(x):
            return (1, 0.6)

        left = balance.Balance(model, carry)
        right = balance.Balance(model, carry)
        self.assertEqual(left(None)[0], 0)
        left.reset()
        o = np.zeros((12, 152), "f")
        o[:, 10] = -1
        o[:, 14] = 1.0
        o[:, 15:17] = [-0.44, 1.22]
        o[:, 82] = 5.0
        orders = np.zeros((12, 8), "f")
        orders[:, 1] = 1.0
        orders[:, 7] = np.arange(12)
        prior = orders[:1].copy()
        prior[:, 5:8] = student.reset_wrist(o[:1]) * student.flip(o[:1, 10])
        for i in range(12):
            prev = max(0, i - 1)
            gate = readiness.ready(model, o[:i], orders[:i])
            decision = left(None)
            self.assertEqual(bool(decision[0]), gate["go"])
            if i >= 5:
                np.testing.assert_allclose([left.own, left.risk], [gate["own"], gate["risk"]], atol=1e-6)
            left.observe(o[i : i + 1], o[prev : prev + 1], prior, orders[i : i + 1])
            self.assertEqual(bool(left.output[3]), not gate["go"])
            prior = orders[i : i + 1]
        self.assertEqual(right.history, 0)
        self.assertIsNone(right.state)
        left.reset()
        self.assertEqual(left.history, 0)
        self.assertIsNone(left.before)
        self.assertIsNone(left.state)

    def test_no_future_information(self):
        for n, v, w in [(4, 1, 0), (5, 0.5, 0.1), (5, 0.9, 0.5), (6, 0.2, 0)]:
            self.assertFalse(balance.allow(n, v, w))
        self.assertTrue(balance.allow(5, 0.51, 0.49))
