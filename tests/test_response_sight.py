"""No weights or game needed. Cover input timing, symmetry and state boundaries."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.response.sight import weights
from research.response.sight.steer import confine, steer
from research.response.sight.value import stack
from research.response.sight.wrist import features, row


def state():
    o = np.zeros(152, "f")
    o[10] = 1.0
    o[3:5] = [0.4, 4.0]
    o[15:22] = [0.4, 1.7, 1.75, 0.06, -0.8, 0.7, 0.0]
    o[24:30] = [0.25, 1.5, 0.09, 0.01, 2.7, 0.23]
    o[36] = 4.0
    return o


class TestSight(unittest.TestCase):
    def test_same_hand_frame_for_both_sides(self):
        o = state()
        keys = np.array([-1.0, 1, 1, 0, 0])
        x = row(o, 0.6, keys)
        o[[3, 10, 15, 19, 24, 27]] *= -1
        keys[0] *= -1
        np.testing.assert_allclose(x, row(o, -0.6, keys))
        changed = x.copy()
        changed[6:8] *= -1
        a, b = features(np.stack([x, changed]))
        self.assertEqual(a.shape, (2, 90))
        np.testing.assert_equal(b[0], b[1])
        self.assertGreater(np.max(abs(a[0, -10:] - a[1, -10:])), 0.05)
        # Last 42 sensors concern other skaters. This small wrist has no such input.
        o[-42:] += 2.0
        np.testing.assert_allclose(x, row(o, -0.6, keys))

    def test_no_lookahead_in_features(self):
        rng = np.random.default_rng(6)
        x = rng.normal(size=(17, 32)).astype("f")
        y = x.copy()
        y[1:] *= -1.0
        self.assertEqual(stack(x).shape, (17, 126))
        np.testing.assert_allclose(stack(x)[0], stack(y)[0])
        self.assertTrue(np.isfinite(stack(np.zeros((3, 32), "f"))).all())

    def test_limits(self):
        rng = np.random.default_rng(72)
        for j in range(10):
            old = np.array([j % 9 - 4, 5.0, 90.0])
            u = confine(old, rng.normal(size=(20, 3)) * 180.0)
            self.assertTrue(np.all(abs(u - old) <= [1.0, 11.5, 17.0]))
            self.assertTrue(np.all(abs(u[:, 2]) <= 92.5))
            np.testing.assert_equal(u[:, 0], np.rint(u[:, 0]))

    def test_ties_prefer_small_adjustments(self):
        class Equal:
            def score(self, x, old, m, moves):
                return np.full(len(moves), 0.4), np.zeros(len(moves)), None

        old = np.array([0.0, 42.0, -7.0])
        pick, _, _ = steer(Equal(), None, old, np.tile(old, (4, 1)))
        np.testing.assert_allclose(pick, old, atol=0.01)

    def test_no_mismatched_release(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "value1.npz"
            np.savez(p, mean=np.zeros(10))
            with self.assertRaises(ValueError):
                weights(p, p.name)
            with self.assertRaises(ValueError):
                weights(p, p.name, True)


if __name__ == "__main__":
    unittest.main()
