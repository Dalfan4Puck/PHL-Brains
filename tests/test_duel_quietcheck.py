"""Readouts from decisions prior to the associated physics steps."""

import unittest
import numpy as np

from research.duel import pace, quietcheck as q


class TestQuiet(unittest.TestCase):
    def test_hit_after_a_reversal_is_not_a_prior_hold(self):
        pulse = np.zeros(39, bool)
        pulse[7] = True
        owner = np.full(39, -1)
        owner[6] = 5
        owner[7:] = 0
        orders = np.array([[0, 20, 0], [1, 25, 6], [0, 19, 10], [0, 24, 10], [0, 25, 12]], "f")
        d = np.array([6, 5, 4.1, 2, 2], "f")
        r = q.scan(orders, d, np.array([0, 3, 7, 10, 13]), owner, pulse, 0)
        self.assertEqual(r["all"]["pitchOrYaw"], 2)
        self.assertEqual(r["all"]["followedByAnother"], 1)
        self.assertEqual(r["all"]["rollReverse"], 1)
        self.assertEqual(r["all"]["scroll"], 2)
        self.assertEqual(r["far"]["soon"], 1)
        self.assertEqual(r["rival"]["soon"], 1)
        self.assertEqual(r["own"]["cutShort"], 1)
        self.assertEqual(r["own"]["noTouch"], 0)
        self.assertEqual(q.reduce([r, r])["all"]["pitchOrYaw"], 4)

    def test_race_only_counts_closest_active_skater_approaching_a_separated_puck(self):
        players = np.zeros((5, 10, 10), "f")
        players[:, :, 0] = 11
        players[:, :, 7] = 10
        players[:, 0, 0] = 6
        players[:, 0, 2] = -5
        players[:, 0, 5] = 1
        players[:, 0, 7] = 5
        players[:, 1, :] = 0  # an inactive slot
        players[1, 4, 7] = 0.3  # goalie near puck
        players[2, 0, 2] = 6  # skating away
        players[3, 5, 0] = 4  # nearer skater
        puck = np.zeros((5, 6), "f")
        puck[4, 1] = 1.2
        fall = np.zeros((5, 10), bool)
        t, j, d, s, ok = pace.pickup(puck, players, fall, pace.DUEL)
        np.testing.assert_array_equal(ok, [True, False, False, False, False])
        self.assertEqual(j[3], 5)
        self.assertEqual(j[0], 0)
        self.assertEqual(d[0], 6)
        self.assertEqual(s[0], 5)

    def test_slowing_alone_does_not_qualify(self):
        old = dict(lastResort=8, ga=1, strip=7, margin=11, flicks=13)
        new = {**old, "flicks": 6}
        self.assertTrue(q.cleared(dict(before=old, after=new)))
        for k, v in dict(lastResort=7, ga=2, strip=6, margin=10, flicks=7).items():
            self.assertFalse(q.cleared(dict(before=old, after={**new, k: v})))
