import unittest
from types import SimpleNamespace

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import rejoin, spar, contrast


def baseline(ticks=110):
    b = np.zeros((ticks, 10, 20))
    puck = np.zeros((ticks, 6))
    puck[:, 0] = 5.0
    return SimpleNamespace(
        b=b, h=np.zeros((ticks, 10, 8)), puck=puck, owner=np.full(ticks, -1), k=0, starts=[4], goal=0
    )


def label(t):
    return rejoin.measured(**vars(t))[0]


class Rejoin(unittest.TestCase):
    def test_episode_boundary_and_score(self):
        t = baseline(10)
        with self.assertRaises(ValueError):
            label(t)
        t.goal = 1
        self.assertAlmostEqual(label(t)[0], 1.4)
        t.k = 1
        self.assertAlmostEqual(label(t)[0], -1.4)
        t.starts = [10]
        with self.assertRaises(ValueError):
            label(t)

    def test_disputed_to_carry(self):
        t = baseline()
        t.b[4:, 0, 11] = 6
        result = label(t)
        self.assertEqual(result[0], 0)
        self.assertGreater(result[1], 0)
        self.assertEqual(result[2], 0)
        t.owner[4:] = 0
        self.assertGreater(label(t)[0], 0.75)
        self.assertEqual(label(t)[1], 0)
        self.assertAlmostEqual(label(t)[2], 0.75)
        t.k = 1
        self.assertEqual(label(t)[1], 0)
        self.assertAlmostEqual(label(t)[2], -0.75)

    def test_braking_and_release(self):
        t = baseline()
        t.b[:4, 0, 11] = -6
        self.assertGreater(label(t)[1], 0)
        t.h[4, 0, :2] = 1.0
        self.assertEqual(label(t)[1], 0)
        t.h.fill(0)
        t.b[:, 0, 11] = -6
        self.assertEqual(label(t)[1], 0)
        t.b[:4, 0, 11] = 0
        self.assertLess(label(t)[1], 0)
        t.puck[:, 1] = 0.55
        self.assertEqual(label(t)[1], 0)

    def test_action_axes_and_invariance(self):
        x = torch.zeros(2, spar.INPUT)
        x[0, 81] = 1
        x[1, 81] = -1
        x[:, 16] = 1
        original = x.clone()
        z = rejoin.relative(x)
        self.assertTrue(torch.equal(x, original))
        self.assertEqual(z.shape, (2, contrast.COUNT, contrast.COUNT + 34))
        i = contrast.COUNT + 10
        self.assertEqual(z[0, 1, i], -1)
        self.assertEqual(z[1, 1, i], 1)
        self.assertTrue((z[:, :, i + 12 :][:, 0] == 0).all())
        self.assertTrue((z[:, 3, i + 12 :] == 0).all())
        self.assertTrue(torch.isfinite(z).all())

    def test_veto_and_wrist(self):
        net = rejoin.Player(2, 0.01)
        scores = torch.zeros(2, 3, contrast.COUNT, 3)
        scores[:, :, 1] = 0.10
        scores[:, :, 9:] = 10.0
        scores[:, 1, 1, 2] = -0.001
        mask = torch.ones(3, 3, dtype=torch.bool)
        mask[2, 0] = False
        self.assertEqual(net.select(scores, mask).tolist(), [1, 0, 0])
        self.assertTrue(mask.all(0)[2])

    def test_activation_and_restoration(self):
        x = torch.zeros(4, spar.INPUT)
        x[1, 2] = 0.6
        x[2, 1] = 0.6
        x[3, 29] = 2
        self.assertEqual(rejoin.active(x).tolist(), [True, False, False, False])
        params = dict(voters=2, mode="both", threshold=0.01, horizon=rejoin.LOOK)
        net = rejoin.restore(params).eval()
        est = net(x)
        self.assertEqual(est.shape, (2, 4, contrast.COUNT, 3))
        self.assertEqual(net.decide(x[2:3], [True] * 3).argmax(1).item(), 0)
        self.assertEqual(net.decide(x[:1], [True] * 3).argmax(1).item(), 0)
        with self.assertRaises(ValueError):
            rejoin.restore({**params, "horizon": 10})
