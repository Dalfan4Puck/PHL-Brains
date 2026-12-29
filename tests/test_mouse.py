import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.mouse import apply, decode


@unittest.skipIf(np is None, "Requires NumPy")
class WristTests(unittest.TestCase):
    def test_rush_first_touch(self):
        # CTU B1692 tape gather-1v1, sixth leg. The initial aim is not a multiple of a tenth.
        a = np.array([1.0, 40.77364, 25.535818], "f")
        b = np.array([1.0, 39.9245, 25.682726], "f")
        u = apply(a, b, np.zeros((3, 4)))
        np.testing.assert_allclose(
            u,
            [[1, 40.47364, 25.535818], [1, 40.17364, 25.635818], [1, 39.97364, 25.635818]],
            rtol=0,
            atol=1.0e-5,
        )
        np.testing.assert_array_equal(a, np.array([1.0, 40.77364, 25.535818], "f"))

    def test_mask_roll_rounding_and_bound(self):
        m = np.array([[1, 4, -24.95, 92.5], [1, 4, -25, 92.5], [1, -3, 1.0, -0.25], [1, -3, 0, 0]], "f")
        u = apply(np.array([0.0, 0.0, 0.0]), np.array([-1, 21, 11]), m)
        np.testing.assert_array_equal(u[:, 0], [1, 2, 1, 0])
        self.assertTrue((u[:, 1] >= -25).all() and (u[:, 2] <= 92.5).all())
        x = apply(np.zeros(3), np.array([4, 0.25, -0.35]), np.zeros((1, 4)))
        np.testing.assert_allclose(x[0], [1, 0.2, -0.4], rtol=0, atol=1.0e-6)
        with self.assertRaises(ValueError):
            apply(np.zeros(3), np.zeros(3), np.zeros((1, 3)))

    def test_yaw_near_half_counts_with_three_and_four_ticks(self):
        # Lines 5v5, decision 784 in leg 2 and decision 18 in leg 11.
        for old, target, expected in [
            (-1.7999201, 15.200081, [2.4000802, 6.7000804, 11.00008, 15.200081]),
            (6.090802, 15.540802, [9.190803, 12.390802, 15.490803]),
        ]:
            out = apply([0, 0, old], [0, 0, target], np.zeros((len(expected), 4)))
            np.testing.assert_array_equal(out[:, 2], np.array(expected, "f"))

    def test_rollout_uses_only_first_state(self):
        # Two live players. One has micro-commands for the middle interval.
        u = np.zeros((3, 2, 12), "f")
        u[:, 0, 5:8] = [4, 12, 6]
        w = np.zeros((10, 2, 4), "f")
        w[3:7, 1] = [1, 4, 9, 11]
        data = dict(commands=u, wrists=w, b=np.zeros((1, 2, 48), "f"), extra=np.zeros((1, 2, 12), "f"))
        a = decode(data, rollout=True)
        self.assertEqual(a.shape, (10, 2, 3))
        np.testing.assert_allclose(a[0, 0], [1, 4, 2])
        np.testing.assert_array_equal(a[:, 1, 0], [0, 0, 0, 1, 2, 3, 4, 3, 2, 1])
        np.testing.assert_array_equal(a[3:7, 1, 1], np.full(4, 9))
        before = np.concatenate([np.zeros((1, 2, 3), "f"), a[[2, 6, 9]]])
        data.update(b=np.zeros((4, 2, 48), "f"), extra=before[:, :, 1:3])
        data["b"][:, :, 35] = before[:, :, 0]
        np.testing.assert_array_equal(decode(data), a)
        data["wrists"] = w[:-1]
        with self.assertRaises(ValueError):
            decode(data, rollout=True)
