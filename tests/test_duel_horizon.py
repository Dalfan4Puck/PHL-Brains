import unittest

import numpy as np

from research.duel import horizon


class Horizon(unittest.TestCase):
    def test_forecast_only_uses_three_frames(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(3, 3, 12)).astype("f")
        s = np.zeros(3, int)
        first = horizon.inputs(x, s)
        blue = horizon.inputs(x * np.tile([-1, 1, -1], 4), 1 - s)
        np.testing.assert_allclose(first, blue)
        with self.assertRaises(ValueError):
            horizon.inputs(x[:, :2], s)
        with self.assertRaises(ValueError):
            horizon.inputs(x, 5 + s)
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            horizon.inputs(x, s)

    def test_disjoint_ticks(self):
        own = np.zeros(150, bool)
        own[39:41] = True
        own[139:141] = True
        end = np.array([40])
        self.assertEqual(horizon.shares(own, end, -10, 0).item(), 0.1)
        self.assertEqual(horizon.shares(own, end, 0, 100).item(), 0.02)
        with self.assertRaises(ValueError):
            horizon.shares(own[:139], end, 0, 100)

    def test_whole_game_cross_fit(self):
        games = np.repeat(np.arange(1, 41), 3)
        marked = np.zeros_like(games)
        fit, check = horizon.fold(games)
        for i in range(5):
            use, h = horizon.fold(games, i)
            self.assertFalse((use & h).any())
            self.assertFalse(np.intersect1d(games[use], games[h]).size)
            np.testing.assert_array_equal(use | h, fit)
            marked += h
        np.testing.assert_array_equal(marked, fit)
        self.assertFalse(marked[check].any())

    def test_forecast_ties_not_half_a_win(self):
        delta = np.array([-0.12, 0.12, 0.051, 0.04, 0.05, -0.99])
        pred = np.array([-0.05, 0, 0.03, -0.2, -0.2, 0.2])
        scores = horizon.comparison(delta, pred)
        self.assertEqual(
            [scores[k] for k in ("n", "material", "correct", "wrong", "ties")], [6, 4, 2, 1, 1]
        )

    def test_metric_is_not_a_constant(self):
        actual = np.array([[0.8, 0.0], [0.15, 0.74]])
        self.assertTrue(horizon.diagnostic(actual, actual[::-1], actual)["passed"])
        self.assertFalse(horizon.diagnostic(actual, actual, actual)["passed"])
