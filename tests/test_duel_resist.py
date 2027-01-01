"""A genuine change is compared with taking no action against that same reply."""

import unittest
from unittest import mock

import numpy as np
from research.duel import duelnet as d, resist, wristduel
from tests.test_duel_duelnet import table


class SharedLesson(unittest.TestCase):
    def setUp(self):
        self.matrix, self.repeat = d.views(table(2))
        self.changes = np.ones(self.matrix.shape[:3], bool)
        self.changes[:, 0] = False

    def test_same_physics_from_the_other_side(self):
        x = self.matrix
        b = resist.opposite(x)
        np.testing.assert_array_equal(resist.opposite(b), x)
        np.testing.assert_array_equal(x[..., d.COL("own")], b[..., d.COL("them")])
        self.assertEqual(b[0, 2, 1, d.COL("current")], 21)
        with self.assertRaises(ValueError):
            resist.opposite(x[:3])

    def test_must_gain_against_that_reply(self):
        x = self.matrix
        h = self.changes
        labels = resist.labels(x, self.repeat, h)
        self.assertFalse(labels[:, 0].any())
        self.assertAlmostEqual(labels[0, 1, 1], 0.06, places=5)
        self.assertAlmostEqual(labels[1, 1, 1], 0.05, places=5)
        # One request never altered the actual command. Its outcome must not be used for learning.
        h[0, 1] = False
        self.assertFalse(resist.labels(x, self.repeat, h)[0, 1].any())
        # A shortened enemy carry is especially valuable in late pursuit.
        h[0, 1] = True
        x[1, :, 0, d.COL("current")] = 75
        x[1, :, 1, d.COL("current")] = 15
        self.repeat[1, d.COL("current")] = 75
        opening = resist.labels(x, self.repeat, h)
        x[0, :, :, d.COL("urgent")] = 1
        self.repeat[0, d.COL("urgent")] = 1
        late = resist.labels(x, self.repeat, h)
        self.assertAlmostEqual(late[0, 1, 0] - opening[0, 1, 0], 0.48, places=5)
        np.testing.assert_array_equal(late[1:], opening[1:])

    def test_swing_trades_off_against_reply(self):
        x = self.matrix
        x[:] = 0
        repeat = self.repeat * 0
        x[0, 1, :, d.COL("movingFree")] = [100, 50, 0]
        target = resist.labels(x, repeat, self.changes)
        self.assertAlmostEqual(target[0, 1, 0], 0.2, places=5)
        self.assertEqual(target[0, 1, 4], 0.5)
        x[0, 0, 2, d.COL("movingFree")] = 100
        impaired = resist.labels(x, repeat, self.changes)
        self.assertLess(impaired[0, 1, 0], target[0, 1, 0])

    def test_match_replies_report_an_actual_intervention(self):
        other = np.array([0, 0, 0, 1])
        test = np.array([2, 0, 1, 0])
        self.changes[0, 2, 0] = False
        z = resist.score(
            dict(matrix=self.matrix, repeat=self.repeat, made=self.changes),
            {"self": test, "other": other},
            np.ones(4, bool),
        )
        got = z["self"]["other"]
        self.assertEqual(got["changed"], 1)
        self.assertEqual(got["requested"], 2)
        self.assertEqual(got["rivalCarry"], 20 + 11)
        with self.assertRaises(ValueError):
            resist.score(dict(matrix=self.matrix), {}, np.array([True, False, True, True]))

    def test_uses_one_model_but_can_disable_a_role(self):
        def pick(a, k):
            return np.array([2]), np.array([0.3])

        with (
            mock.patch.object(wristduel, "validate"),
            mock.patch.object(wristduel.rating, "unpack", return_value=pick) as load,
        ):
            f = wristduel.choose({}, dict(joint=True), ["challenge", "hold"])
            load.assert_called_once()
            for role in (1, 2):
                self.assertEqual(f(np.zeros(1), np.zeros(1), role), (2, 0.3))
            g = wristduel.choose({}, dict(joint=True), ["challenge"])
            self.assertEqual(g(np.zeros(1), np.zeros(1), 1), (0, 0.0))
