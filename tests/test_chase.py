import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc
from research.duel import chase


class Backcheck(unittest.TestCase):
    def test_first_opportunity_and_incomplete_window(self):
        carry = np.zeros(190, bool)
        carry[5:12] = carry[20:83] = carry[93:141] = carry[155:] = True
        ok = np.ones_like(carry)
        ok[110:120] = ok[99:106] = False
        self.assertEqual(
            list(chase.episodes(carry, ok)), [(27, 83, 67), (106, 141, 141), (162, 190, 189)]
        )

    def test_miss_high_hit_and_return(self):
        n = 148
        own = np.zeros(n, bool)
        enemy = np.zeros_like(own)
        enemy[:42] = True
        gap = np.ones(n)
        plane = gap.copy()
        body = gap + 2
        dz = gap * 0.3
        pulse = own.copy()
        events = {}

        def result():
            return chase.result(7, 42, 42, enemy, own, gap, plane, dz, body, pulse, events)

        self.assertEqual(result()["kind"], "far")
        plane[43] = 0.1
        self.assertEqual(result()["kind"], "far")
        plane[41] = 0.3
        self.assertEqual(result()["kind"], "high")
        dz[41] = 0.13
        self.assertEqual(result()["kind"], "close")
        pulse[42] = True
        self.assertEqual(result()["kind"], "touch")
        events[42] = dict(held=False, separated=True)
        self.assertEqual(result()["kind"], "checked")
        self.assertTrue(result()["separated"])
        self.assertFalse(result()["returned"])
        enemy[107:] = True
        self.assertTrue(result()["returned"])
        self.assertEqual(result()["status"], "rival")
        pulse[42] = False
        with self.assertRaises(ValueError):
            result()
