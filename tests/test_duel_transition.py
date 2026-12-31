import unittest

import numpy as np

from research.duel import transition as t, spills, turnfilm


class FirstWin(unittest.TestCase):
    def test_need_half_second_in_window_without_intervening_return(self):
        initial = np.r_[np.zeros(8, int), np.full(50, -1), np.full(50, 5)]
        self.assertEqual(t.recovery(initial, {"tick": 8}, 5), 58)
        initial[14] = 0
        self.assertEqual(t.recovery(initial, {"tick": 8}, 5), -1)
        self.assertEqual(t.recovery(initial[:-1], {"tick": 8}, 5), -1)
        initial[7] = -1
        with self.assertRaises(ValueError):
            t.recovery(initial, {"tick": 8}, 5)

    def test_first_run_is_distinct_from_total_ticks(self):
        o = np.r_[np.full(9, -1), np.full(60, 5), np.full(5, -1), np.full(28, 5), np.zeros(140)]
        a = t.trace(o, 9, 5)
        self.assertEqual(
            [a[k] for k in ("hold", "retained", "free", "other", "one", "lostInOne")],
            [60, 88, 5, 107, 0, 1],
        )
        self.assertTrue(t.trace(o[:80], 9, 5)["unobserved"])
        self.assertFalse(t.trace(o[:80], 9, 5)["lostInOne"])

    def test_compare_prefix_through_gain(self):
        q = dict(hit=9, start=33)
        a = dict(early="0", earliestPossibleTick="34", identicalPhysicsTicks="34")
        self.assertTrue(t.common(q, q, a))
        for k in a:
            self.assertFalse(t.common(q, q, dict(a, **{k: "1" if k == "early" else "33"})))
        self.assertFalse(t.common(q, dict(hit=10, start=33), a))

    def test_only_later_decisions_show_recognition(self):
        n = 30
        tick = sum(t.timing(j) for j in range(3))
        x = np.zeros((n, 85))
        x[3:, 1:3] = 0.7
        x[3:5, 84] = 1
        r = t.signals(tick, 100, x, x, True)
        self.assertEqual(r["recognized"], t.timing(3))
        self.assertEqual(r["opponentRecognized"], t.timing(3))
        self.assertEqual((r["turnsBefore"], r["turnsAfter"]), (1, 1))
        with self.assertRaises(ValueError):
            t.signals(tick, 101, x, x, False)

    def test_expiry_and_reach_can_coincide(self):
        n = 32
        o = np.r_[np.zeros(n - 1), -1]
        h = np.zeros((n, 10, 8))
        b = np.zeros((n, 10, 48))
        b[:, :, 28] = 1
        h[0, 0, :2] = 1
        puck = np.zeros((n, 6))
        puck[:, 2] = 1.40
        self.assertEqual(spills.reasons(31, o, b, h, puck, 0)[0], ["time"])
        puck[-1, 2] = 2.85
        self.assertEqual(spills.reasons(31, o, b, h, puck, 0)[0], ["time", "reach"])
        h[-1, 5, :2] = 1
        self.assertEqual(spills.reasons(31, o, b, h, puck, 0)[0], ["opponent", "reach"])

    def test_film_does_not_call_expiry_a_steal(self):
        r = dict(hold=80, start=20)
        end = dict(why=["time"], end=100, gap=0.3)
        title, note = turnfilm.describe(r, end, "Blue", "Red", 124, True)
        self.assertIn("Recovers", title)
        self.assertIn("0.30 m", note)
        self.assertIn("Red has it again at 1.24", note)
