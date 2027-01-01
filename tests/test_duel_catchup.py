"""Catch a moving player with a motion forecast. Only observations at action time are inputs."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import catchup, spar, stridepath as path


class PathTest(unittest.TestCase):
    @staticmethod
    def context(count=1):
        x = torch.zeros(count, spar.INPUT)
        x[:, 2] = 0.95
        x[:, 16:21] = torch.tensor([0, 1, 0, 0, 0])
        x[:, 45:47] = torch.tensor([0, 1])
        x[:, 48] = 1
        x[:, 67:69] = torch.tensor([0.5, 0])
        x[:, 81:83] = torch.tensor([1.0, 0.0])
        x[:, -14] = 1.5
        x[:, -10] = 0.6
        x[:, -9] = 0.5
        return x

    def test_axes_and_clock(self):
        for slot in (0, 5):
            me = np.zeros((2, 10, 48), "f")
            me[:, :, 10] = 1
            me[:, slot, 1] = [1, -1]
            me[:, slot, 4] = 3
            body = np.zeros((70, 10, 48), "f")
            body[:, slot, 4] = np.arange(70) + 4
            body[:, 5 - slot, 6] = 8
            disk = np.zeros((70, 6), "f")
            disk[:, 0] = 7
            z = path.project(body, disk, me, slot, [0, 15])
            np.testing.assert_allclose(z[0, :, 0], [20, 40, 60])
            np.testing.assert_allclose(z[1, :, 0], [-35, -55, -70])
            np.testing.assert_allclose(z[:, :, 3], 8)
            np.testing.assert_allclose(z[:, :, 4], [[4] * 3, [-4] * 3])
            np.testing.assert_array_equal(z[:, :, 6], [[1, 1, 1], [1, 1, 0]])

    def test_goal_stops_measurement(self):
        b = np.zeros((50, 10, 48), "f")
        h = np.zeros((50, 10, 8), "f")
        p = np.zeros((50, 6), "f")
        o = np.r_[[0] * 15, [-1] * 30, [5] * 5]
        a = path.grade(b, h, p, o, 0, np.array([10]), 1)[0]
        row = dict(zip(path.FIELDS, a, strict=True))
        self.assertAlmostEqual(row["own"], 0.05)
        self.assertAlmostEqual(row["loose"], 0.3)
        self.assertEqual(row["margin"], 0)
        self.assertEqual(row["goals"], 1)
        self.assertEqual(
            path.grade(b, h, p, o, 1, np.array([10]), 1)[0, path.FIELDS.index("conceded")], 1
        )
        with self.assertRaises(ValueError):
            path.grade(b, h, p, o, 1, np.array([10]), 0)

    def test_cost_separates_reaching_and_running_into_an_opponent(self):
        x = self.context()
        rival = torch.tensor([0.0, 6.0, 0.0, 6.0]).expand(1, 3, -1)
        positions = (
            torch.tensor([[0.0, 0.0], [0.0, 4.5], [0.0, 6.0]]).reshape(1, 3, 1, 2).expand(-1, -1, 3, -1)
        )
        costs = catchup.span(x, positions, rival)
        self.assertEqual(int(costs.argmin()), 1)
        self.assertTrue(path.active(x)[0])
        x[:, 1:3] = torch.tensor([[0.95, 0.0]])
        self.assertFalse(path.active(x)[0])

    def test_drive_preserves_signed_lateral_key(self):
        x = self.context()
        x[:, 16] = -1
        player = catchup.Pursuit().eval()
        commands = player.keys(x, player.options[None])
        self.assertEqual(tuple(commands.shape), (1, 8, 24))
        np.testing.assert_allclose(commands[0, :, 14], [-1, -1, 0, 1, -1, -1, -1, -1])
        np.testing.assert_allclose(commands[0, 0, 19:], 0)
        with torch.inference_mode():
            future, moves, results = player.forecast(x, player.options[None])
        self.assertEqual(tuple(future.shape), (4, 1, 3, 6))
        self.assertEqual(tuple(moves.shape), (4, 1, 8, 3, 2))
        self.assertEqual(tuple(results.shape), (4, 1, 8, catchup.OUTPUT))
        x[:, -10] = 0
        self.assertFalse(player.decide(x, [True, True, False]).any())

    def test_probability_correction_compares_only_the_chosen_axis(self):
        actions = torch.tensor([[1, 4, 1], [2, 0, 2], [0, 1, 3], [1, 1, 0], [2, 4, 4]])
        option = torch.tensor([[1, 0, 0], [0, 4, 0], [0, 0, 0], [3, 0, 0], [0, 4, 0]])
        prob = torch.tensor([[0.25] * 4 + [0.2] * 10]).expand(5, -1).clone()
        prob[4, 8] = 0.02
        measured = torch.ones(5, 1)
        model = torch.tensor([[0.1, 0.3, 0.4]]).unsqueeze(-1).expand(5, -1, -1)
        r = catchup.corrections(actions, option, prob, measured, model)
        np.testing.assert_array_equal(r["eligible"], [True, True, False, True, False])
        np.testing.assert_allclose(r["corrected"][:4, 0], [2.6, -2.8, 0.2, 0.2], atol=0.0001)
