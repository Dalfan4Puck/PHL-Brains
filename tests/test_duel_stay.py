import unittest

import numpy as np
import torch

from research.duel import contrast, spar, stay


class KeepControl(unittest.TestCase):
    def test_only_single_recent_contact_without_stolen_puck(self):
        n = 70
        u = np.ones(n)
        own = -u
        hit = np.zeros((n, 10), bool)
        body = np.zeros(n, bool)
        hit[0, 0] = True

        def check():
            return np.flatnonzero(
                stay.near_after_expiry(own, hit, body, 0.25 * u, 1.3 * u, 1.8 * u, 0.1 * u, body, 0)
            )

        np.testing.assert_array_equal(check(), np.arange(31, 56))
        hit[44, 5] = True
        np.testing.assert_array_equal(check(), np.arange(31, 44))
        body[29] = True
        self.assertFalse(len(check()))
        hit[0, 5] = True
        body[:] = False
        self.assertFalse(len(check()))

    def test_unofficial_bridge_does_not_change_exact_possession_or_moving_time(self):
        n = 75
        b = np.zeros((n, 10, 48), "f")
        h = np.zeros((n, 10, 8), "f")
        b[:, :, 28] = 1
        b[:, 5, 22] = 5
        b[:, 0, 11] = 6
        h[0, 0, :2] = 1
        puck = np.zeros((n, 6), "f")
        puck[:, 3] = 6
        puck[:, 2] = 1.38
        owner = np.full(n, -1)
        owner[:31] = 0
        y = stay.measured(b, h, puck, owner, 0, [0], 0)
        puck[31:, 2] = 3
        z = stay.measured(b, h, puck, owner, 0, [0], 0)
        np.testing.assert_allclose(y[0, 1:], [0.31, 0.31])
        np.testing.assert_allclose(z[0, 1:], [0.31, 0.31])
        self.assertGreater(y[0, 0], z[0, 0])
        with self.assertRaises(ValueError):
            stay.measured(b, h, puck, owner, 0, [1], 0)
        self.assertLess(stay.measured(b, h, puck, owner, 0, [1], -1)[0, 0], 0)

    def test_one_supported_change_and_no_sacrifice_of_control(self):
        player = stay.Player(2, 0.012)
        effects = torch.zeros((2, 2, contrast.COUNT, 3))
        effects[:, :, 5, :] = 0.06
        effects[:, :, 10, :] = 0.08
        effects[:, :, 3, :] = 0.11
        effects[:, :, 3, 2] = -0.02
        pick = player.select(effects, torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool))
        self.assertEqual(pick.tolist(), [10, 5])
        x = torch.zeros((1, spar.INPUT))
        self.assertFalse(player.decide(x, [True, True, True]).any())
        x[0, 1] = 0.7
        self.assertTrue(stay.active(x)[0])
        self.assertEqual(player.decide(x, [True, True, True]).argmax(), 0)
        x[0, -17] = 1.5
        self.assertFalse(stay.active(x)[0])

    def test_visible_features_match_carry_gate(self):
        obs = np.zeros((1, 160), "f")
        obs[0, 10] = -1
        obs[0, 18] = 0.21
        obs[0, 15:17] = [1, 2]
        obs[0, 24:26] = [1, 1.5]
        p = np.zeros((1, 11 + 2 * len(spar.mind.HORIZONS)), "f")
        p[0, 1] = 0.75
        u = np.zeros((1, 8), "f")
        x = spar.handed(obs, obs, obs, p, u, u)
        self.assertAlmostEqual(x[29], 0.63, places=6)
        self.assertAlmostEqual(x[-17], 0.5)
        self.assertTrue(stay.active(x))
