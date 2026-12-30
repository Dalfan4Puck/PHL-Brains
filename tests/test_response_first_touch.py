"""Small synthetic assignments. No game, weights or archives needed."""

import unittest
import numpy as np
from research.response.sight.first_touch import contacts, first_guest, matched, report


class FirstTouch(unittest.TestCase):
    def setUp(self):
        self.hit = np.zeros((80, 10), "f")
        self.who = np.zeros_like(self.hit, dtype="i1")
        self.who[5:, 6] = 1

    def result(self):
        return contacts(self.hit, self.who, 5, 6).tolist()

    def test_minimum_time_and_contest(self):
        self.hit[4, 1] = 1
        self.hit[5:8, 6] = 0.125
        self.assertEqual(self.result(), [1, 1, 0])
        self.hit[8, 6] = 0.125
        self.assertEqual(self.result(), [1, 1, 1])
        self.hit[7, 0] = 1
        self.assertEqual(self.result(), [1, 1, 0])
        self.hit[5, 1] = 1
        self.assertEqual(self.result(), [1, 0, 0])

    def test_follow_up_after_a_pause(self):
        def later(n):
            return contacts(self.hit, self.who, 5, 6, quiet_frames=n).tolist()

        self.hit[5:11, 6] = 1
        self.assertEqual(later(0), [1, 1, 1])
        self.assertEqual(later(1), [1, 1, 0])
        self.hit[12, 6] = 1
        self.assertEqual(later(1), [1, 1, 1])
        self.assertEqual(later(2), [1, 1, 0])
        self.hit[15, 6] = 1
        self.assertEqual(later(2), [1, 1, 1])
        self.assertEqual(later(3), [1, 1, 0])
        self.hit[14, 2] = 1
        self.assertEqual(later(2), [1, 1, 0])

    def test_pause_must_fit_inside_the_original_window(self):
        self.hit[[5, 21], 6] = 1
        self.assertEqual(contacts(self.hit, self.who, 5, 6, 2).tolist(), [1, 1, 0])
        for n in (-1, 15):
            with self.assertRaises(ValueError):
                contacts(self.hit, self.who, 5, 6, n)

    def test_no_credit_after_a_switch(self):
        self.hit[[11, 26], 6] = 1
        self.assertEqual(self.result(), [1, 1, 1])
        self.who[14, 6] = 0
        self.assertEqual(self.result(), [1, 1, 0])
        self.who[11:, 6] = 0
        self.assertEqual(self.result(), [0, 0, 0])

    def test_time_window_and_race(self):
        self.hit[65, 6] = 1
        self.assertEqual(self.result(), [0, 0, 0])
        self.hit[64, 6] = 1
        self.assertEqual(self.result(), [1, 1, 0])
        self.hit[28, 1] = 1
        self.assertEqual(self.result(), [1, 0, 0])

    def test_attribution(self):
        self.assertEqual(first_guest(self.who, 1, 75), (5, 6))
        self.assertIsNone(first_guest(self.who * 0, 0, 0))
        with self.assertRaises(ValueError):
            first_guest(self.who, 0, 75)
        self.who[10, 5] = 1
        with self.assertRaises(ValueError):
            first_guest(self.who, 1, 76)

    def test_same_history_before_the_first_decision(self):
        keys = "body puck aim flag roles hand commands hit".split()
        a = {k: np.zeros(6) for k in keys}
        b = {k: np.zeros(6) for k in keys}
        b["commands"][3] = 1
        self.assertTrue(matched(a, b, 3))
        b["body"][3] = 1
        self.assertFalse(matched(a, b, 3))

    def test_resample_source_games_together(self):
        a, b = np.zeros(3), np.ones(3)
        r = report([(("5v5-G001-123", 0), a, b), (("5v5-G001-123", 1), b, a)], 100)
        self.assertEqual(r["games"], 1)
        self.assertEqual(r["firstTouch"]["range90"], [0, 0])
