"""The carrier can only predict future movement from its own current view."""

import unittest
from types import SimpleNamespace

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import anticipation as a
from research.duel import rushview as h


class Forecast(unittest.TestCase):
    def test_motion_and_handedness(self):
        b = np.zeros((16, 10, 13), "f")
        b[:, :, 5] = 1
        b[4, :, 0] = 2
        b[4, 5, 0] = 5
        b[4, 0, 7:10] = [3, 0.1, 1.25]
        b[4, 5, 7:10] = [4, 0.2, 1.5]
        puck = np.zeros((16, 6), "f")
        puck[4, :3] = [3, 0.1, 1]
        world = SimpleNamespace(body=b, puck=puck)
        y = h.targets(world, np.array([0, 0]), np.array([0, 0]), np.array([5, 5]), np.array([1, -1]), 4)
        np.testing.assert_allclose(y[:, 2], [1, -1])
        np.testing.assert_allclose(y[:, 3], [1.25, 1.25])
        np.testing.assert_allclose(y[:, 5], [3, -3])
        np.testing.assert_allclose(y[:, 7], [1, -1])
        np.testing.assert_allclose(y[:, 12], [0.25, 0.25])
        self.assertTrue(all(k % 7 and k % 8 for k in h.LEARN))
        self.assertEqual(len(h.LEARN), 30)

    def test_forecast_sees_only_the_original_sensor(self):
        torch.manual_seed(42)
        d = h.sep.N
        n = a.base.DIMS["inputs"]
        raw = a.export(a.new(), torch.zeros(d), torch.ones(d))
        view = a.anticipate(raw)
        x = np.zeros((2, n), "f")
        x[1, d:] = 99
        y = view(x)
        self.assertEqual(y.shape, (2, n + a.AUX))
        np.testing.assert_array_equal(y[:, :n], x)
        np.testing.assert_allclose(y[0, n:], y[1, n:], atol=1e-6)
        with self.assertRaises(ValueError):
            view(x[:, :d])

    def test_no_pass_for_extra_giveaways(self):
        b = dict(current=12, margin=6, movingFree=10, swings=0, ga=0, gf=0, opponentTook=2)
        compare = {
            name: dict(first=b, second=b, changed=15, passed=True, player=dict(b, current=16, margin=12))
            for name in a.base.NAMES
        }
        control = {name: dict(player=b) for name in a.base.NAMES}
        report = dict(alone=control, forecast=compare)
        self.assertTrue(a.check(report))
        compare["pursuit"]["player"]["opponentTook"] = 3
        self.assertFalse(a.check(report))
        compare["pursuit"]["player"]["opponentTook"] = 1
        compare["seize"]["changed"] = 9
        self.assertFalse(a.check(report))
