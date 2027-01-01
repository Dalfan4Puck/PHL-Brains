import unittest
import numpy as np

from research.duel import deflect as d, motion, trajectory
from research.mentor import student
from research.duel import strikepath


class Deflection(unittest.TestCase):
    def test_unchanged_wrist_and_return(self):
        old = np.array([[0, -3, 82]], "f")
        orders = np.zeros((1, 12, 2, 8), "f")
        orders[0, :, 1, 5:] = old
        orders[0, :, 1, 7] = np.arange(82, 70, -1)
        q = dict(keys=orders, prior=old, seat=[1], raw=np.ones((1, 92), "f"))
        actions = d.commands(q, 0)
        np.testing.assert_array_equal(actions[0], orders[0, :, 1, 5:])
        np.testing.assert_allclose(actions[1, :3], np.tile(old, (3, 1)))
        self.assertTrue((actions >= student.LO).all() and (actions <= student.HI).all())
        first = np.broadcast_to(old, (d.N, 1, 3))
        self.assertTrue(
            (
                np.abs(np.diff(np.concatenate((first, actions), axis=1), axis=1))
                <= student.LIMIT + 0.0001
            ).all()
        )
        q["keys"][0, 5, 1, 7] = 11.0
        with self.assertRaisesRegex(ValueError, "reference hand"):
            d.commands(q, 0)

    def test_mirror(self):
        z = np.zeros((2, 3), "f")
        pair = d.menu(z, np.array([1, -1], "f"), z)
        np.testing.assert_allclose(pair[0] * [-1, 1, -1], pair[1])
        self.assertAlmostEqual(float(pair[0, 4, 2, 2]), -24)
        with self.assertRaisesRegex(ValueError, "Invalid hand"):
            d.menu(z, np.zeros(2), z)

    def test_repeated_requested_strokes(self):
        y = np.zeros((6, d.N + 1, len(d.FIELDS)), "f")
        y[1, -1, d.FIELDS.index("10.x")] = 0.031
        y[2, 0, d.FIELDS.index("20.y")] = 0.121
        y[3, 0, d.FIELDS.index("ended")] = 1
        y[4, 1, d.FIELDS.index("10.x")] = 2.0
        self.assertEqual(d.points(y).shape, (6, d.N + 1, len(d.TIMES), len(d.OBS)))
        np.testing.assert_array_equal(d.stable(y, np.array([0, 0, 0, 0, 0, 0.011])), [1, 0, 0, 0, 1, 0])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            d.stable(y[:, :-1], np.zeros(len(y)))


class TestForecast(unittest.TestCase):
    def test_rotation_and_relative_targets(self):
        o = np.zeros((3, 92), "f")
        o[:, 10] = [1, -1, 1]
        o[:, 13] = [0, 0, 1]
        o[:, 14] = [1, 1, 0]
        seats = np.array([0, 1, 1], np.uint8)
        y = np.zeros((3, d.N + 1, len(d.FIELDS)), "f")
        y[:, 1, d.FIELDS.index("10.x")] = 0.1
        y[:, 1, d.FIELDS.index("20.z")] = 0.25
        y[:, 1, d.FIELDS.index("own")] = 0.75
        y[:, 0, d.FIELDS.index("own")] = 0.25
        z = trajectory.truth(o, seats, y)
        np.testing.assert_allclose(z[:, 1, :4], [[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, -1, 0]])
        np.testing.assert_allclose(z[:, 1, 12], 0.5)
        np.testing.assert_array_equal(z[:, 0], 0)
        with self.assertRaisesRegex(ValueError, "ordinary run"):
            trajectory.truth(o, seats, y, 3)

    def test_aims_see_only_one_observation(self):
        o = np.zeros((2, 92), "f")
        o[:, 10] = [1, -1]
        o[:, 14] = 1
        old = np.zeros((2, 3), "f")
        order = np.zeros((2, 8), "f")
        order[:, 7] = [-6, 6]
        response = (
            motion.Motion(65, 15, 16).eval(),
            tuple(np.full(size, k, "f") for size in (65, 15, (3, 6)) for k in (0, 1)),
            {},
        )
        x, u, aims = trajectory.encode(o, old, order, response)
        self.assertEqual(x.shape, (2, 103))
        self.assertEqual(u.shape, (2, d.N, 46))
        self.assertEqual(aims.shape, (2, d.N, 3, 3))
        a, b, w = trajectory.encode(o[:1], old[:1], order[:1], response)
        for ref, got in [(x, a), (u, b), (aims, w)]:
            np.testing.assert_allclose(ref[:1], got, atol=1e-5)

    def test_forecast_requires_both_horizons(self):
        truth = np.zeros((2, d.N, 12 + len(trajectory.EVENTS)), "f")
        truth[:, 1, :4] = 2
        pred = truth.copy()
        self.assertTrue(trajectory.passed(trajectory.assess(truth, pred)))
        pred[:, :, 2:4] = 0
        self.assertFalse(trajectory.passed(trajectory.assess(truth, pred)))
        self.assertFalse(trajectory.passed([]))

    def test_only_the_trailing_player_needs_the_clear(self):
        p = np.zeros((3, 2, d.N, 12 + len(trajectory.EVENTS)), "f")
        p[:, :, 1, 12 + trajectory.EVENTS.index("clear")] = 0.35
        p[:, :, 2, 12 + trajectory.EVENTS.index("own")] = 0.19
        idx, _ = trajectory.rank(p, np.array([False, True]), 0.08, 0.6)
        np.testing.assert_array_equal(idx, [2, 1])
        p[:, :, 1, 12 + trajectory.EVENTS.index("bad")] = 1
        idx, _ = trajectory.rank(p, np.array([False, True]), 0.08, 0.6)
        np.testing.assert_array_equal(idx, [2, 2])

    def test_goals_or_bad_return_block_activation(self):
        y = np.zeros((12, d.N + 1, len(d.FIELDS)), "f")
        y[:, :, d.FIELDS.index("last")] = 40
        y[:, 1, d.FIELDS.index("own")] = 0.25
        picks = np.ones(12, int)
        card = trajectory.results(y, picks)
        self.assertTrue(trajectory.supports(card))
        y[0, 1, d.FIELDS.index("bad")] = 0.1
        card = trajectory.results(y, picks)
        self.assertAlmostEqual(card["after"]["bad"], 0.01)
        self.assertFalse(trajectory.supports(card))
        y[0, 1, d.FIELDS.index("bad")] = 0
        y[0, 1, d.FIELDS.index("ended")] = -1
        self.assertFalse(trajectory.supports(trajectory.results(y, picks)))


class TestPlay(unittest.TestCase):
    def scene(self):
        o = np.zeros((1, 152), "f")
        o[0, 10] = o[0, 14] = 1.0
        o[0, 34] = -35
        read = np.array([[0.02, 0.04, 0.94]], "f")
        u = np.zeros((1, 8), "f")
        return o, read, u

    def test_only_on_risk_and_the_permitted_role(self):
        o, read, u = self.scene()
        o[0, 82] = 1.4
        self.assertEqual(strikepath.role(o, read), "defender")
        read[0, 1:] = (0.89, 0.09)
        self.assertEqual(strikepath.role(o, read), "carrier")
        o[0, 86] = 3
        self.assertIsNone(strikepath.role(o, read))
        read[0] = (1, 0, 0)
        self.assertIsNone(strikepath.role(o, read))
        o[0, 17] = 5
        self.assertIsNone(strikepath.role(o, read))

    def test_cut_off_when_puck_gets_away(self):
        o, read, u = self.scene()
        player = strikepath.Stroke(
            ("defender",), lambda *args: (3, 0.15, d.menu(u[:, 5:], o[:, 10], u[:, 5:])[0, 3])
        )
        for _ in range(3):
            np.testing.assert_array_equal(player.act(o, o, o, read, u, u), u)
        chosen = player.act(o, o, o, read, u, u)
        self.assertGreater(chosen[0, 7], 0)
        self.assertEqual(player.count, 1)
        np.testing.assert_array_equal(chosen[:, :5], u[:, :5])
        o[0, 17] = 4.0
        np.testing.assert_array_equal(player.act(o, o, o, read, chosen, u), u)
        self.assertEqual(player.left, 0)
        player.reset()
        self.assertEqual(player.t, 0)

    def test_no_rapid_reversal(self):
        plan = np.array([[0, 0, -5], [0, 0, -10], [0, 0, -15]], "f")
        self.assertFalse(strikepath.compatible(np.array([0, 0, -8]), np.zeros(3), plan))
        self.assertTrue(strikepath.compatible(np.array([0, 0, 8]), np.zeros(3), plan))
        plan[0, 0] = 2
        self.assertFalse(strikepath.compatible(np.zeros(3), np.zeros(3), plan))

    def test_direction_is_in_the_current_hand(self):
        o, _, _ = self.scene()
        o[0, 86] = 1.0
        np.testing.assert_allclose(trajectory.space(o), [[[0, 1], [-1, 0]]])
        o[0, 10] = -1
        np.testing.assert_allclose(trajectory.space(o), [[[0, 1], [1, 0]]])
        pred = np.zeros((4, 1, d.N, 12 + len(trajectory.EVENTS)), "f")
        pred[:, :, 1, 3] = 2.0
        pred[:, :, 2, 3] = -2.0
        for risk, wanted in [(True, 1), (False, 0)]:
            idx, _ = trajectory.rank(pred, np.array([risk]), 0.08, 0.4, trajectory.space(o))
            self.assertEqual(int(idx[0]), wanted)
