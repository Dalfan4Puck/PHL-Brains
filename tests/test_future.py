"""Position value must vanish from the live path. The grade is only a target."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy and PyTorch") from exc

from research.duel import routes, stride, future


def fixture(hold):
    o = np.zeros((1, 33, 92), "f")
    o[0, :, 10] = o[0, :, 14] = 1
    o[0, :, 16] = 2
    o[0, :, 33:35] = [0, -8]
    r = o.copy()
    # The opponent is two metres ahead towards our net, attacking at speed.
    r[0, :, 12] = 2
    r[0, :, 4] = 6
    r[0, :, 30:32] = [0, 6]
    d = dict(
        row=np.array([[1, 0, 0]]),
        valid=np.ones((1, 33), bool),
        owner=np.full((1, 33), 2),
        touch=np.zeros((1, 33, 4), bool),
    )
    for start, end in hold:
        d["owner"][0, 3 + start : 3 + end] = 1
    return future.record(o, r, d)


class Gap(unittest.TestCase):
    def test_no_lookahead_in_the_position(self):
        x = fixture([])
        y = fixture([(0, 17)])
        z = fixture([(0, 9), (10, 18)])

        def get(t, field):
            return t["y"][0, future.NAMES.index(field)]

        self.assertEqual(get(x, "attack"), 1)
        self.assertEqual(get(y, "streak"), 1)
        self.assertEqual(get(z, "streak"), 0)
        self.assertAlmostEqual(get(z, "mine"), get(y, "mine"))
        self.assertEqual(get(y, "denied"), 0)
        self.assertEqual(get(fixture([(5, 30)]), "denied"), 1)
        for key in ("state", "scene", "goal"):
            np.testing.assert_array_equal(x[key], y[key])
            np.testing.assert_array_equal(y[key], z[key])

    def test_goals_do_not_move_when_we_project_a_stride(self):
        x = fixture([])
        state, goal, scene = [torch.tensor(x[i]) for i in ("state", "goal", "scene")]
        q = future.vec(state, goal, scene)
        yaw = state.clone()
        yaw[:, 2] = np.pi * 0.5

        def change(t):
            a, b = t.unbind(-1)
            return torch.stack([b, -a], -1)

        moved = future.vec(yaw, change(goal), change(scene.reshape(-1, 2)).reshape(1, -1))
        torch.testing.assert_close(q, moved, atol=1e-5, rtol=1e-5)

    def test_all_routes_have_the_same_unchanged_reference(self):
        state = torch.zeros((3, 9))
        base = torch.from_numpy(routes.KEYS[[2, 7, 8]])
        scene = torch.zeros((3, 11))
        scene[:, 1] = -12
        scene[:, 3] = 6
        scene[:, 4] = 8
        visible = torch.zeros((3, 4, 7))
        visible[:, :, 1] = 1
        visible[:, :, 3] = 3
        visible[:, :, 6] = 1
        width = future.vec(state, scene[:, :2], visible[:, 0]).shape[1]
        model = [future.Outcome(width)]
        grade = future.valuation(model)
        trial, w = routes.options(stride.Stride(), state, base, scene, visible, grade=grade)
        self.assertTrue(torch.isfinite(trial).all())
        self.assertEqual(trial.shape, (3, len(routes.KEYS), 8))
        self.assertTrue((w > 3.79).all())
        torch.testing.assert_close(trial[:, 0], trial[torch.arange(3), [2, 7, 8]])
