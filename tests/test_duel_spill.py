"""Mechanics and scoring for a real choice between protecting and settling."""

import unittest
import numpy as np
import torch

from research.duel import spill as s, shoulderfit as b


class TestSpill(unittest.TestCase):
    def example(self):
        y = np.zeros((2, b.N + 1, len(b.ice.FIELDS)), dtype="f")
        y[..., b.COL("clock")] = 150
        y[0, :, b.COL("owner")] = 1
        y[0, [1, 2, 3, -1], b.COL("firstLoss")] = 1
        y[0, [2, -1], b.COL("opponentTook")] = 1
        z = np.zeros((*y.shape[:2], 2), "i2")
        z[:, 1:3] = 1
        return y, z

    def test_competing_risks(self):
        y, z = self.example()
        y[0, 1, b.COL("own")] = 0.6
        a = s.targets(y, z)
        self.assertEqual(a.shape, (2, b.N, 12))
        np.testing.assert_allclose(
            a[0, :4, :4], [[0, 0.5, 0, 0.5], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0.5, 0, 0.5]]
        )
        np.testing.assert_array_equal(a[1, :, 0], 1)
        np.testing.assert_array_equal(a[:, 0, 4:], 0)
        self.assertAlmostEqual(float(a[0, 1, 6]), 0.9, places=5)
        y[1, 1, b.COL("firstLoss")] = 1
        with self.assertRaises(ValueError):
            s.targets(y, z)

    def test_prefer_spill_over_steal(self):
        p = torch.zeros(3, 1, b.N, 12)
        p[:, :, :, 3] = 9
        p[:, :, 1, 3] = -1
        p[:, :, 1, 2] = 9
        self.assertEqual(s.select(p, False)[0].item(), 0)
        self.assertEqual(s.select(p, True)[0].item(), 1)
        p[:, :, 1, 4] = -3
        self.assertEqual(s.select(p, True)[0].item(), 0)

    def test_classification_keeps_level(self):
        net = s.Outcome(**s.DIMS).eval()
        x = torch.randn(2, s.DIMS["inputs"])
        k = torch.from_numpy(b.action_features(x.numpy()))
        y = net(x, k)
        self.assertEqual(y.shape, (2, b.N, 12))
        self.assertTrue((y[:, 0, 4:] == 0).all())
        self.assertTrue((y[:, 0, :4] != 0).any())
        loss = s.cost(y, torch.from_numpy(s.targets(*self.example())))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_two_opponents(self):
        original = dict(current=1, margin=4, movingFree=2, swings=1, ga=0, gf=1, opponentTook=2)
        q = {}
        for name in b.NAMES:
            row = dict(original, opponentTook=1, current=3, margin=5)
            q[name] = dict(
                equal=dict(player=original),
                separate=dict(first=original, second=original, passed=True, changed=11, player=row),
            )
        self.assertTrue(s.qualifies(q))
        q["seize"]["separate"]["player"]["opponentTook"] = 3
        self.assertFalse(s.qualifies(q))
        with self.assertRaises(ValueError):
            b.validate(dict(version=s.VERSION, passed=False))
