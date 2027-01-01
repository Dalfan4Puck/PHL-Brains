"""Moving frames, live policy dimensions and the prediction of a real stick."""

import unittest
from unittest.mock import patch
import numpy as np

from research.duel import matchpath as m, mind, playpath


class HumanMotion(unittest.TestCase):
    def test_live_reference_in_both_hands(self):
        o = np.zeros((2, 152), "f")
        o[:, 10] = [1, -1]
        o[:, 15:17] = [0.70, 1.95]
        o[:, 18] = 0.025
        o[:, 19:22] = [2.0, 0.5, 0.7]
        o[:, 24:26] = [0.50, 2.3]
        o[:, 26] = 0.20
        o[:, 27:29] = [-1.0, 2.5]
        x = mind.perception(o, o, o)
        a, b = m.references(x)
        self.assertEqual(a.shape, (2, 3, 3))
        np.testing.assert_allclose(a[:, -1], [[-0.20, 0.35, 0.175], [0.20, 0.35, 0.175]], atol=0.0001)
        np.testing.assert_allclose(b[:, -1], [[-0.50, 0.55, 0.105], [0.50, 0.55, 0.105]], atol=0.0001)
        first = m.features(x, np.array([1, 2]))
        self.assertEqual(first.shape, (2, len(m.USE) + 2))
        x[:, [12, 20, 23, 81]] = 15.0
        np.testing.assert_array_equal(first, m.features(x, np.array([1, 2])))

    def test_hidden_coordinates_never_enter(self):
        rng = np.random.default_rng(95)
        x = rng.normal(size=(16, 175)).astype("f")
        role = np.tile([1, 2], 8)
        a = m.features(x, role)
        x[:, 121:] = np.nan
        np.testing.assert_array_equal(m.features(x, role), a)
        with self.assertRaises(ValueError):
            m.features(x, np.zeros(16))

    def test_unscaled_height_and_deviations(self):
        x = np.zeros((4, 175), "f")
        keys = np.zeros((4, 3, 42), "f")
        keys[:, 0, 14:23] = [0, 0.1, 0.33] * 3
        keys[:, 2, 14:23] = [0, 0.1, 0.825] * 3
        expected = np.zeros((4, 3, 3), "f")
        expected[:] = [0, 0.1, 0.2]
        with patch.object(m, "predict", return_value=expected):
            features = playpath.extend(None, x, keys, np.array([1, 1, 2, 2]))
        self.assertEqual(features.shape, (4, 3, playpath.DIMS["options"]))
        np.testing.assert_array_equal(features[:, :, :42], keys)
        np.testing.assert_allclose(features[:, 0, 42:], 0.0, atol=1e-6)
        np.testing.assert_allclose(features[:, 2, -3:], 0.30, atol=1e-6)
        with self.assertRaises(ValueError):
            m.residual(keys[:1], expected)

    def test_forecast_needs_both_roles(self):
        def report(error):
            return dict(
                n=10,
                prediction={"error": [0, 0, error]},
                hold={"error": [0, 0, 0.2]},
                velocity={"error": [0, 0, 0.3]},
            )

        self.assertTrue(m.accepted({"carry": report(0.1), "check": report(0.1)}))
        self.assertFalse(m.accepted({"carry": report(0.1), "check": report(0.2)}))
