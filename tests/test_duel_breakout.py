import unittest

import numpy as np

from research.duel import breakout


class TestBreakout(unittest.TestCase):
    def setUp(self):
        self.owner = np.full(260, -1, "i1")
        self.owner[:10] = 5
        self.hit = dict(tick=10, beaten=True, separated=True, held=True)
        self.stride = np.zeros(260, bool)
        self.dist = np.full(260, 40.0)

    def read(self):
        return breakout.follow(self.owner, 0, self.hit, self.stride, self.dist)

    def test_one_run_and_shorter_second_capture(self):
        self.owner[10:20] = 0
        self.owner[30:80] = 0
        self.owner[90:250] = 0
        self.stride[90:] = True
        self.dist[120:] -= 3
        r = self.read()
        self.assertEqual((r["first"], r["start"], r["end"]), (10, 30, 80))
        self.assertFalse(r["breakout"] or r["sustained"] or r["clear"])

    def test_stays_free_and_makes_progress(self):
        self.owner[10:110] = 0
        self.stride[20:44] = True
        self.dist[40:] -= 2
        self.assertFalse(self.read()["free"])
        self.stride[44] = True
        r = self.read()
        self.assertTrue(r["sustained"] and r["free"] and r["breakout"])
        self.assertEqual((r["stride"], r["breakoutAt"]), (20, 40))
        self.dist[40:45] += 1
        self.assertFalse(self.read()["breakout"])

    def test_return_limits_clean_credit(self):
        self.owner[32:38] = 5
        self.owner[38:] = 0
        self.hit["held"] = False
        r = self.read()
        self.assertTrue(r["returnedFirst"])
        self.assertFalse(r["free"] or r["clear"] or r["held"])
        self.assertIsNone(r["first"])
        self.owner[10:14] = 0
        self.assertFalse(self.read()["returnedFirst"])

    def test_first_second_must_be_observable(self):
        self.hit["held"] = False
        self.assertTrue(self.read()["clear"])
        self.owner[110:] = 5
        self.assertTrue(self.read()["clear"])
        r = breakout.follow(self.owner[:109], 0, self.hit, self.stride[:109], self.dist[:109])
        self.assertFalse(r["clear"])
        self.assertTrue(r["short"])
        self.owner[109] = 5
        self.assertFalse(self.read()["clear"])

    def test_brief_gap_sensitivity_without_stitching_moves(self):
        self.owner[10:63] = 0
        self.owner[78:160] = 0
        self.stride[50:102] = True
        self.dist[63:] -= 3
        self.assertFalse(self.read()["withGap"])
        self.stride[102] = True
        self.assertTrue(self.read()["withGap"])
        self.assertFalse(self.read()["breakout"])
        self.owner[75] = 5
        self.assertFalse(self.read()["withGap"])
        self.owner[75] = -1
        self.owner[78] = -1
        self.stride[103] = True
        self.assertFalse(self.read()["withGap"])

    def test_short_win_and_late_progress(self):
        self.owner[10:] = 0
        r = breakout.follow(self.owner[:76], 0, self.hit, self.stride[:76], self.dist[:76])
        self.assertTrue(r["held"] and r["shortExit"] and r["shortHold"])
        self.stride[220:245] = True
        self.dist[230:] -= 10
        self.assertFalse(self.read()["breakout"])
        self.hit["held"] = False
        with self.assertRaises(ValueError):
            self.read()

    def test_rink_ends_and_pushing(self):
        b = np.zeros((90, 10, 48))
        h = np.zeros((90, 10, 12))
        x = np.zeros((90, 6))
        b[:, :, 10] = 1
        b[:, 0, 6] = np.arange(90) * 0.04
        b[:, 5, 6] = 12 - np.arange(90) * 0.04
        b[:, [0, 5], 13] = 4.1
        x[:, 0] = 5
        h[:50, 0, :2] = 1
        free, d = breakout.skating(b, h, x, np.zeros(90), 0)
        _, e = breakout.skating(b, h, x, np.zeros(90), 5)
        self.assertFalse(free[:50].any())
        self.assertTrue(free[50:].all())
        self.assertAlmostEqual(d[0] - d[-1], 3.56)
        self.assertAlmostEqual(e[0] - e[-1], 3.56)
