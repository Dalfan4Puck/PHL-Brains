import unittest
from unittest.mock import patch
import numpy as np
from research.duel import arcplay, curve, mind, rake
from research.mentor import student


class Interpolation(unittest.TestCase):
    def test_direction_and_intermediate_are_distinct(self):
        path = np.array([[[10, 0], [12, 1], [18, 6], [17, 3], [12, -4]]], "f")
        x, mid, truth, rate, braking = curve.vectors(path)
        np.testing.assert_array_equal(mid, [[-3, -5]])
        np.testing.assert_array_equal(truth, [[-1, -3]])
        np.testing.assert_array_equal(rate, [[6, 5]])
        self.assertEqual(braking.tolist(), [True])
        other = path.copy()
        other[:, 3] = 0
        np.testing.assert_array_equal(curve.vectors(other)[0], x)

    def test_expected_motion_brakes_against_change(self):
        old = np.array([20, 0], "f")
        move = np.array([4, 10], "f")
        np.testing.assert_allclose(curve.goal(old, move, old + move), old + 2 * move)
        np.testing.assert_allclose(curve.goal(old, move, old - move), old - move)
        self.assertTrue((curve.goal(old, -move, old + 100) <= student.HI[1:]).all())

    def test_rate_and_range_are_bounded(self):
        net = curve.Wrist()
        d = mind.arrays(net, "curve.net.")
        d.update({"curve.mu": np.zeros(18, "f"), "curve.sd": np.ones(18, "f")})
        cfg = dict(version=curve.VERSION, passed=True)
        fn = curve.read(d, cfg)
        test = np.stack([student.HI[1:], student.LO[1:]])
        x = fn(test, -test, test, test[::-1])
        self.assertTrue((x <= student.HI[1:]).all() and (x >= student.LO[1:]).all())
        self.assertTrue((abs(x - test) <= student.LIMIT[1:] + 1e-4).all())
        with self.assertRaises(ValueError):
            curve.read(d, dict(cfg, passed=False))

    def test_declining_preserves_the_neural_request_even_after_a_stroke(self):
        seen = []

        def interpolate(c, r, p, t):
            seen.append((c, r, p, t))
            return c + np.array([0, 1], "f")

        player = arcplay.Sweep((None, interpolate))
        o = np.zeros((1, 92), "f")
        o[0, 10] = -1
        pose = np.zeros((1, 8), "f")
        pose[0, 6:8] = [19, 7]
        ask = pose.copy()
        ask[0, :6] = [1, 1, 1, 0, 0, -1]

        def fake(self, o, one, three, belief, prior, req):
            chosen = req.copy()
            self.output = [-1, 0.2, 1.0, 1.0]
            self.key = 2
            self.count += 1
            return chosen

        def decline(self, o, one, three, belief, prior, req):
            self.output = [0.0] * 4
            return req

        with patch.object(rake.Follow, "act", fake):
            moved = player.act(o, o, o, None, pose, ask)
        np.testing.assert_array_equal(moved[0, :6], ask[0, :6])
        self.assertEqual(moved[0, 7], 6)
        self.assertAlmostEqual(player.last[2], 1 / student.LIMIT[2])
        with patch.object(rake.Follow, "act", decline):
            same = player.act(o, o, o, None, moved, ask)
        self.assertIs(same, ask)
        self.assertEqual(len(seen), 1)
        self.assertEqual(player.count, 1)
        player.reset()
        self.assertIsNone(player.angle)
