import unittest

import numpy as np
import torch

from research.duel import mind, takeback, winchance as w


class Preserve(unittest.TestCase):
    def test_bounds_and_restarts(self):
        a = np.zeros((145, 2), "i1")
        b = a.copy()
        b[1:51, 0] = 1
        a[90:140, 0] = 1
        a[4, 1] = 1
        q = w.outcome(a, b, np.array([0, 1, 2]))
        np.testing.assert_array_equal(q[:, :3], [[1, 1, 1], [1, 1, 1], [1, 0, 1]])
        a[120, 0] = 0
        self.assertEqual(w.outcome(a, b, np.array([0]))[0, 0], 0)
        a[3, 0] = 1
        with self.assertRaises(ValueError):
            w.outcome(a, b, np.array([0]))
        with self.assertRaises(ValueError):
            w.outcome(a, b, np.array([6]))

    def test_readout_projection_ignores_future_and_other_features(self):
        o = np.zeros((4, 92), "f")
        x = mind.perception(o, o, o)
        self.assertEqual(x.shape, (4, w.WIDTH))
        long = np.zeros((4, 159), "f")
        long[:, : w.WIDTH] = x
        long[:, w.WIDTH :] = 999
        cfg = dict(version=w.VERSION, passed=True, count=w.COUNT, steps=w.STEPS)
        weights = {"deny.chance.mu": np.zeros(w.WIDTH, "f"), "deny.chance.sd": np.ones(w.WIDTH, "f")}
        for j in range(w.COUNT):
            weights.update(mind.arrays(w.Chance(), f"deny.chance.{j}."))
        read = w.read(weights, cfg)
        v = read(torch.from_numpy(x))
        torch.testing.assert_close(v, read(torch.from_numpy(long)))
        self.assertTrue(((v >= 0) & (v <= 1)).all().item())
        with self.assertRaises(ValueError):
            w.read(weights, dict(cfg, passed=False))

    def test_independent_estimate_changes_only_the_veto(self):
        p = torch.zeros(2, 3, 7, len(takeback.LABELS))
        p[:, :, 0, takeback.LABELS.index("pastBlade")] = 0.7
        p[:, :, 1, takeback.LABELS.index("wonFull")] = 0.6
        hold = torch.tensor([0.34, 0.35, 0.8])
        c, v = takeback.decide(p, hold=hold)
        b, vv = takeback.decide(p, False, hold)
        self.assertEqual(c.tolist(), [1, 0, 0])
        self.assertEqual(b.tolist(), [1, 1, 1])
        torch.testing.assert_close(v, vv)
        with self.assertRaises(ValueError):
            takeback.decide(p, hold=hold[:, None])
