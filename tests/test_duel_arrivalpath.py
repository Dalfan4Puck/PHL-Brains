"""Pick a route from ordinary sensors and keep the original player when uncertain."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import arrivalpath as route, catchup, spar


class Routes(unittest.TestCase):
    def test_loose_low(self):
        x = np.zeros((6, spar.INPUT), "f")
        x[:, 0] = 0.72
        x[:, -14] = 1.25
        x[0, 0] = 0.59
        x[1, -14] = 0.5
        x[2, -14] = 2.66
        x[3, 29] = 2
        x[4, 34] = 0.87
        wanted = [False, False, False, False, True, True]
        np.testing.assert_array_equal(route.active(x), wanted)
        np.testing.assert_array_equal(route.boards(x), wanted[:4] + [False, True])
        np.testing.assert_array_equal(route.active(torch.from_numpy(x)), wanted)

    def test_control_weight(self):
        y = torch.zeros((3, 12))
        y[1:, 6] = 1.0
        y[2, 1] = 0.7
        np.testing.assert_allclose(route.reward(y), [0.04, 0.12, 0.52])

    def test_course_comparison(self):
        guide = torch.zeros((2, 2, 3, 2))
        guide[0, 1, :, 0] = 1.0
        guide[1, 1, :, 1] = -1.0
        act = torch.zeros((2, 4, 3, 2))
        act[:, 1, :, 0] = 1.0
        act[:, 2, :, 1] = -1.0
        act[:, 3, :, 0] = 3.0
        score = route.advantage(act, guide, 1)
        np.testing.assert_array_equal(score.argmax(-1), [1, 2])
        np.testing.assert_allclose(score[:, 0], 0)
        np.testing.assert_allclose(route.advantage(act + 36, guide - 10, 1), score)
        self.assertTrue((score[:, 3] < 0).all())

    def test_same_travel_and_no_new_turn_with_possession(self):
        torch.manual_seed(catchup.SEED)
        b = catchup.Pursuit().eval()
        r = route.policy().eval()
        for key, value in b.state_dict().items():
            self.assertTrue(torch.equal(value, r.state_dict()[key]))
        x = torch.zeros((1, spar.INPUT))
        x[:, 1] = 0.93
        self.assertEqual(spar.take(r.decide(x, [True, True, False])[0].numpy()), [0, 0, 0])

    def test_only_supported_and_both_sides_of_race(self):
        good = dict(corrected=0.2, supported=280)
        effects = dict.fromkeys(["own", "margin", "original"], good)
        effects["loose"] = dict(corrected=-0.05)
        r = dict(forecast=dict(chosen=[0.2], blind=[0.3]), effect=effects)
        self.assertTrue(route.qualifies(r))
        effects["own"] = dict(corrected=-0.03)
        self.assertFalse(route.qualifies(r))
        effects["margin"] = dict(supported=10)
        self.assertFalse(route.qualifies(r))
        with self.assertRaises(ValueError):
            route.restore(dict(algorithm=route.VERSION, routeSteps=10))
