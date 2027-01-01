"""Independent perception, wrist limits and time before the opponent wins it."""

import unittest
from unittest.mock import patch
import numpy as np

from research.mentor import student
from research.duel import contestice as ice, encounter as arm, rake


class TestEncounter(unittest.TestCase):
    def test_no_double_count_on_recovery(self):
        owner = np.array([-1, 0, 0, 0, -1, 0, 0, 5, 5, 0])
        self.assertEqual(ice.ongoing(owner, 0, 2), (1, 2))
        self.assertEqual(ice.ongoing(owner, 0, 4), (1, 0))
        self.assertEqual(ice.ongoing(owner, 5, 4), (-1, 0))
        self.assertEqual(ice.ongoing(owner, 5, 5), (0, 0))
        self.assertEqual(ice.ongoing(owner, 5, 8), (1, 1))
        self.assertEqual(ice.ongoing(np.full(200, 5), 5, 2), (1, 100))

    def test_both_ordinary_runs(self):
        moves = ice.ACTIONS
        self.assertEqual(moves.shape, (10, 2))
        np.testing.assert_array_equal(moves[0], [0, 0])
        np.testing.assert_array_equal(moves[-1], [0, 0])
        self.assertEqual(len(set(map(tuple, moves[:-1]))), 9)

    def test_reachable_only(self):
        obs = np.zeros((1, 152), "f")
        tips = np.zeros((3, 2), "f")
        p = np.zeros(3, "f")
        attack = np.array([[0.04, 0.91, 0.05]], "f")
        defend = attack[:, [0, 2, 1]]
        self.assertEqual(arm.sight(obs, attack, tips, p), 1)
        self.assertEqual(arm.sight(obs, defend, tips, p), 2)
        self.assertEqual(arm.sight(obs, attack, tips + 4, p), 0)
        self.assertEqual(arm.sight(obs, attack[:, [1, 0, 2]], tips, p), 0)
        obs[0, 29] = 1.9
        obs[0, 24] = 1.9
        self.assertEqual(arm.sight(obs, defend, tips, p), 0)
        obs[0, 27] = -8
        self.assertEqual(arm.sight(obs, defend, tips, p), 2)
        obs[0, 18] = 1.2
        self.assertEqual(arm.sight(obs, defend, tips, p), 0)

    def test_no_key_changes_and_respect_limits(self):
        rng = np.random.default_rng(14)
        for h in [1, -1]:
            for _ in range(24):
                prior = np.zeros((1, 8), "f")
                prior[0, 5:] = rng.uniform(student.LO, student.HI)
                prev = np.clip(
                    prior[0, 5:] + rng.uniform(-1, 1, 3) * student.LIMIT, student.LO, student.HI
                )
                unchanged = prior.copy()
                unchanged[0, :5] = [h, 1, 0, 1, 0]
                ask = arm.proposed(prior, unchanged, h, prev)
                np.testing.assert_array_equal(ask[:1], unchanged)
                self.assertTrue((ask[:, :5] == unchanged[0, :5]).all())
                new = ask[1:, 5:]
                self.assertTrue(((new >= student.LO) & (new <= student.HI)).all())
                delta = new - prior[0, 5:]
                self.assertTrue((abs(delta) <= student.LIMIT + 0.0001).all())
                before = prior[0, 5:] - prev
                reversal = (before * delta < 0) & (np.minimum(abs(before), abs(delta)) > [0.5, 3, 3])
                self.assertFalse(reversal.any())

    def test_in_contact_keep_neural_roll_and_limit_residual(self):
        prior = np.zeros((1, 8), "f")
        prior[0, 6] = 29
        request = prior.copy()
        request[0, 5] = 1
        request[0, 7] = 2
        ask = arm.proposed(prior, request, 1, prior[0, 5:], carrying=True, close=True)
        self.assertTrue((ask[:, 5] == 1).all())
        self.assertTrue((abs(ask[:, 6:] - request[0, 6:]) <= 0.24 * student.LIMIT[1:] + 0.00001).all())
        self.assertGreater(np.ptp(ask[:, 7]), 0.0)

    def test_directions(self):
        v = np.array([0.0, 1.0], "f")
        z = v * 0
        a = arm.ways(1, v, z, 2 * v, v, -4 * v)
        self.assertLess(a[0, 0] * a[1, 0], 0)
        b = arm.ways(2, v, z, 2 * v, v, -4 * v)
        self.assertLess(b[0, 1], 0)
        self.assertGreater(b[1, 1], 0)
        self.assertTrue(np.isfinite(arm.ways(2, z, z, z, z, z)).all())

    def test_turnover_stops_check_and_decline_is_unchanged(self):
        with (
            patch.object(arm.observer, "Tracker") as eyes,
            patch.object(arm.tipcast, "predict") as predict,
            patch.object(arm, "options") as menu,
        ):
            eyes.return_value.step.return_value = np.array([[0.04, 0.03, 0.93]], "f")
            predict.return_value = (np.zeros((1, 3, 2), "f"), np.zeros((1, 3), "f"))
            o = np.zeros((1, 152), "f")
            orig = np.zeros((1, 8), "f")
            orig[0, 6] = 30
            aims = np.repeat(orig, 3, axis=0)
            aims[2, 7] = 4
            menu.return_value = rake.Contact(3, None, None, aims, np.zeros((2, 2), "f"))
            duel = arm.Duel((None, None, None), lambda *a: (0, 0.0))

            def run(prior=orig):
                return duel.act(o, o, o, None, prior, orig)

            for _ in range(4):
                self.assertIs(run(), orig)
            self.assertEqual(duel.count, 0)
            duel.reset()
            duel.decide = lambda *a: (2, 1.0)
            for _ in range(3):
                self.assertIs(run(), orig)
            u = run()
            self.assertEqual(u[0, 7], 4)
            eyes.return_value.step.return_value = np.array([[0.04, 0.93, 0.03]], "f")
            run(u)
            self.assertEqual(duel.left, 0)
            self.assertEqual(duel.tail, arm.TAIL - 1)
            self.assertEqual(menu.call_count, 2)
