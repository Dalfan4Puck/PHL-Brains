"""The route teacher knows the future. Its student sees only the live view."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Need NumPy and PyTorch") from exc

from research.duel import coast, contain, routes, rushes
from tests.test_observer import sample


class Pursuit(unittest.TestCase):
    def test_orthogonal_frames_and_opposite_teams(self):
        a = sample()[:, 0].copy()
        a[:, 11:15] = [[1.0, 2.0, 1.0, 0.0], [-3.0, -7.0, 0.0, 1.0]]
        b = coast.relative(a, a[::-1])
        np.testing.assert_allclose(b, [[5.0, -2.0], [2.0, 5.0]])

    def test_free_stride_keeps_the_initial_direction_in_a_turn(self):
        pose = torch.tensor(
            [
                [1.0, 2.0, np.pi / 2, 0.0, 6.0, 1.0, 0.23, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 6.0, -1.0, 0.45, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )

        def coast_only(params):
            return params.new_zeros((len(params), 6))

        actions = torch.zeros(2, 4, 5)
        actions[:, :, 1:3] = 1.0
        out = coast.move(coast_only, pose, actions)
        torch.testing.assert_close(out[:, :2], torch.tensor([[2.6, 2.0], [0.0, 1.6]]))
        self.assertLess(out[1, 6], 0.28)
        self.assertGreater(out[0, 6], 0.23)
        torch.testing.assert_close(out[:, 2], pose[:, 2] + pose[:, 5] * coast.DT)

    def test_inputs_ignore_the_opposing_command_and_event_clock(self):
        a = sample()[:1, 2].copy()
        b = sample()[:1, 0].copy()
        key = np.zeros((1, 8), "f")
        x = routes.sense(a, b, key)
        a[:, [0, 1, 11, 12]] = 1234.0
        b[:, [0, 1, 11, 12]] = 111.0
        a[:, 92:] = 987.0
        b[:, 92:] = 456.0
        np.testing.assert_array_equal(routes.sense(a, b, key), x)
        a[:, 84] += 1.4
        self.assertFalse(np.array_equal(x, routes.sense(a, b, key)))

    def test_the_current_controls_do_not_receive_a_spurious_gain(self):
        m = contain.Line(6, 32).eval()
        baseline = torch.from_numpy(routes.KEYS[1:])
        score = contain.advantage([m], torch.rand(len(baseline), 6), baseline)
        n = torch.arange(len(baseline))
        self.assertTrue((score[:, 0] == 0).all())
        torch.testing.assert_close(score[n, n + 1], torch.zeros(len(n)), atol=1e-6, rtol=0.0)

    def test_turn_mirrors_and_expires_immediately_after_a_change_of_control(self):
        for sign in (1, -1):
            controller = contain.Pursuit(lambda *a: (1, 0.2))
            o = sample()[:1, 0].copy()
            o[0, [10, 17, 29, 82]] = [sign, 4, 3, 4]
            u = np.zeros((1, 8), "f")
            y = np.array([[0.0, 0.05, 0.95]], "f")
            for _ in range(3):
                controller.act(o, y, u)
            self.assertEqual(u[0, 0], -sign)
            self.assertEqual(u[0, 2], 1)
            v = np.zeros_like(u)
            controller.act(o, y[:, [0, 2, 1]], v)
            self.assertEqual(controller.count, 0)
            np.testing.assert_array_equal(v, 0)
            controller.reset()
            self.assertFalse(controller.previous)

    def test_teacher_discounts_a_route_through_a_wall(self):
        pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 1.0, 1.0, 0.0]]).expand(2, -1)
        scene = torch.tensor(
            [[0.0, -20.0, 0.0, 38.0, 5.0, 0.0, 1.0], [0.0, -20.0, 0.0, 38.0, 0.4, 0.0, 1.0]]
        )
        target = torch.tensor([[0.0, 2.3, 0.0, 3.0, 0.0, -6.0, 1.0]]).expand(2, -1)
        result = routes.assess(pose, scene, target)
        self.assertGreater(result[0, 0], result[1, 0])
        self.assertEqual(result[0, 4], 0)

    def test_only_the_first_sustained_rush_counts(self):
        n = 55
        b = np.zeros((n, 10, 60))
        x = np.zeros((n, 6))
        b[:, 5, 6] = -1.2
        b[:, 5, 13] = -5.0
        x[:, 2] = -2.0
        h = np.zeros((n, 10, 8))
        tip = np.zeros((n, 10, 3))
        touch = np.zeros(n, int)
        touch[1:15] = 5
        touch[17:37] = 5
        touch[39:] = 5
        travel = rushes.rush(touch, x, b, h, tip, np.zeros((n, 8)), 0, {"hits": []})
        self.assertEqual((travel["start"], travel["stop"]), (17, 37))
        self.assertEqual(travel["handTime"], 0)
        self.assertEqual(travel["bodyTime"], 20)
