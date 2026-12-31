"""Check the geometry, timing, and isolation of the skating-only policy."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires torch and NumPy") from exc

from research.duel import spar, breakup, contrast


class Approach(unittest.TestCase):
    def test_coast_and_ownership(self):
        b = np.zeros((7, 10, 35), "f")
        b[:, :, 1] = b[:, :, 10] = b[:, :, 28] = 1
        b[:, 5, 6] = -2
        b[:, 5, 13] = -7
        b[1, 0, 13] = -7
        b[2, 0, 13] = 7
        b[4:, 0, 6] = -1.5
        b[5, 0, 13] = 5
        puck = np.zeros((7, 6), "f")
        puck[:, 2] = -5
        puck[:, 5] = -6
        owner = np.array([5, 5, 5, 0, 0, 0, -1])
        x = breakup.exposed(b, puck, owner, 0)
        self.assertGreater(x[2], x[0])
        self.assertGreater(x[0], x[1])
        self.assertEqual(x[3], 0)
        self.assertGreater(x[4], x[3])
        self.assertEqual(x[5], 0)
        self.assertGreater(x[6], 0)
        # A side change with the same geometry must cost the same.
        b[:, [0, 5]] = b[:, [5, 0]]
        b[:, :, [6, 13]] *= -1
        b[:, :, 8] = b[:, :, 26] = 1
        b[:, :, 10] = b[:, :, 28] = 0
        puck[:, [2, 5]] *= -1
        owner = np.where(owner >= 0, 5 - owner, -1)
        np.testing.assert_allclose(x, breakup.exposed(b, puck, owner, 1), atol=1e-4)

    def test_actual_features_early_rush(self):
        o = np.zeros((1, 152), "f")
        o[0, 10] = 1
        o[0, 16] = 4
        o[0, 34] = 32
        o[0, 81] = 2
        o[0, 85] = 6
        o[0, 18] = 0.1
        reading = np.zeros((1, 11 + len(spar.mind.HORIZONS) * 2), "f")
        reading[0, :3] = [0.3, 0.12, 0.58]
        prior = np.zeros((1, 8), "f")
        x = spar.handed(o, o, o, reading, prior, prior)
        self.assertTrue(breakup.active(x))
        for i, value in ((18, 0.6), (16, 1.9), (85, 0.5), (81, -3)):
            altered = o.copy()
            altered[0, i] = value
            y = spar.handed(altered, o, o, reading, prior, prior)
            self.assertFalse(breakup.active(y))
        reading[0, 1] = 0.7
        self.assertFalse(breakup.active(spar.handed(o, o, o, reading, prior, prior)))

    def test_clock(self):
        cost = np.arange(60) * 0.1
        points = np.zeros(len(cost))
        points[19] = 2
        points[40] = 1
        values = breakup.outcomes(cost, points, np.array([0, 20, 43]))
        np.testing.assert_allclose(values, [[0.1, -1.9, -2.9], [-2, -3, -3], [-1.7] * 3], atol=1e-6)

    def test_gates_and_no_wrist(self):
        m = breakup.Line(2, 0.01).eval()
        x = torch.zeros(1, spar.INPUT)
        x[0, [2, -14, -9]] = torch.tensor([0.85, 1.2, 0.6])
        self.assertTrue(breakup.active(x)[0])
        with torch.no_grad():
            for model in m.fits:
                # A stronger wrist score cannot change the wrist.
                model.delta[-1].bias[3:6] = 1
                model.delta[-1].bias[-3:] = 2
            self.assertEqual(spar.take(m.decide(x, [True] * 3)[0].numpy()), [1, 0, 0])
            x[0, 2] = 0
            self.assertEqual(spar.take(m.decide(x, [True] * 3)[0].numpy()), [0, 0, 0])
            cfg = dict(
                mode="both",
                stride=spar.SPAN,
                inputs=spar.INPUT,
                sizes=list(spar.SIZES),
                algorithm="breakup-1",
                horizons=[20, 40, 75],
                threshold=0.01,
                voters=2,
            )
            copy = spar.read(spar.weights(m), cfg)[0]
            self.assertIsInstance(copy, contrast.Panel)
            cfg["horizons"][0] = 15
            with self.assertRaises(ValueError):
                spar.read(spar.weights(m), cfg)
