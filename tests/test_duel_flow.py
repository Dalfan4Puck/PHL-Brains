"""A human movement is a forecast in the player's frame. Only practice supplies its future."""

import unittest
import json

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy and PyTorch") from exc
from research.duel import battles, imitate, translate, flow
from research.mentor import student


def sample():
    o = np.zeros((1, 152), "f")
    o[0, [10, 14]] = 1
    o[0, 15:18] = [0.1, 1.6, 1.6]
    o[0, 24:27] = [0.3, 1.5, 0.06]
    o[0, 29] = 0.25
    o[0, 80:83] = [-1, 2, 2.2]
    o[0, 84:88] = [2, -1, -0.3, 1.55]
    return o


def models():
    style = imitate.Sweep(width=16, modes=2).eval()
    n = translate.state(
        sample(),
        sample(),
        sample(),
        np.zeros((1, 3), "f"),
        np.zeros((1, 5), "f"),
        np.zeros(1, "f"),
        np.array([3]),
    ).shape[1]
    motor = translate.Inverse(n, width=16).eval()
    with torch.no_grad():
        motor.net[-1].weight.zero_()
        motor.net[-1].bias.fill_(3.0)
    data = {}
    for prefix, m, size in [("arc.", style, 83), ("inv.", motor, n)]:
        data.update({prefix + k: v.numpy() for k, v in m.state_dict().items()})
        data[prefix + "mu"] = np.zeros(size, "f")
        data[prefix + "sd"] = np.ones(size, "f")
    human = dict(
        passed=dict(both=True, carrier=True, defender=True), delay=3, future=[2, 4, 7], model=style.cfg
    )
    inv = dict(passed=True, future=[2, 4, 7], cfg=motor.cfg)
    return data, json.loads(json.dumps(dict(human=human, motor=inv, amount=0.4, visible=True)))


class Paths(unittest.TestCase):
    def test_blind_for_every_history(self):
        seq = [sample() for _ in range(3)]

        def view():
            return torch.from_numpy(battles.inputs(*seq))

        initial = view()
        self.assertEqual(initial.shape, (1, 83))
        for i in range(3):
            seq[i][:, 80:88] = [3, 4, 5, 1, 5, 6, 3, 3]
            self.assertFalse(torch.equal(initial, view()))
            torch.testing.assert_close(imitate.blind(initial), imitate.blind(view()), rtol=0, atol=0)
        seq[2][:, 15] += 0.4
        self.assertFalse(torch.equal(imitate.blind(initial), imitate.blind(view())))

    def test_relative_future_rotates_with_skater(self):
        b = np.zeros((3, 13), "f")
        b[:, 4:6] = [[0, 1], [1, 0], [0, -1]]
        b[:, :2] = [[0, 0], [3, 5], [4, 3]]
        b[:, 7:10] = [[0.3, 0.1, 1.5], [4.5, 0.1, 4.7], [3.7, 0.1, 1.5]]
        p = np.zeros((3, 6), "f")
        view = battles.local(np.ones(3, "f"), b, p, b)
        moves = battles.path(view[:1], view[None, 1:])
        np.testing.assert_allclose(moves, 0, atol=3e-7)
        view[1, 24] += 0.5
        before = battles.path(view[:1], view[None, 1:])
        view[:, 10] = -1
        np.testing.assert_allclose(before * [-1, 1, 1], battles.path(view[:1], view[None, 1:]))

    def test_no_reset_in_label_or_history(self):
        seq = np.repeat(sample()[None], 32, axis=1)
        ctl = np.zeros((1, 32, 2, 8), "f")
        data = dict(valid=np.ones((1, 32), bool), row=np.array([[7, 0, 0]]), controls=ctl)
        seq[0, :, 24] = np.arange(32)
        pieces = translate.pieces(seq, data)
        self.assertEqual(len(pieces["g"]), 22)
        np.testing.assert_array_equal(pieces["m"][0, :, 0], [2, 4, 7])
        ctl[0, 12:, 1, 7] = 30.0
        z = translate.pieces(seq, data)
        # Windows through the 11-to-12 jump are removed, including prior motion.
        self.assertEqual(len(z["g"]), 12)

    def test_wrist_bound_history_and_handedness(self):
        data, cfg = models()
        model = flow.Follow(flow.read(data, cfg))
        o = sample()
        order = np.zeros((1, 8), "f")
        order[0, 1:3] = 1.0
        order[0, 5] = 1.0
        before = order.copy()

        def update():
            return model.act(o, o, o, order.copy(), order.copy())

        for _ in range(3):
            np.testing.assert_array_equal(update(), before)
        b = update()
        np.testing.assert_array_equal(b[:, :6], before[:, :6])
        self.assertTrue((b[0, 6:] > 0).all())
        self.assertTrue((b[0, 6:] < 0.4 * student.LIMIT[1:]).all())
        self.assertEqual(model.output[-1], 1.0)
        o[0, 17] = 6.0
        np.testing.assert_array_equal(update(), before)
        self.assertEqual(model.output[-1], 0.0)
        self.assertFalse(model.correction.any())
        o[0, 10] = -1
        o[0, 17] = 2.0
        c = update()
        np.testing.assert_allclose(c[:, 6:], b[:, 6:] * [1, -1])
        order[0, 6:] = [79.0, -91.0]
        np.testing.assert_allclose(update()[0, 6:], [80.0, -92.5])
        model.reset()
        self.assertEqual(model.tick, 0)
        np.testing.assert_array_equal(update(), order)

    def test_will_not_load_incompatible_inputs(self):
        data, cfg = models()
        cfg["motor"]["future"] = [2, 3, 7]
        with self.assertRaises(ValueError):
            flow.read(data, cfg)
        cfg["motor"]["future"] = [2, 4, 7]
        cfg["human"]["passed"]["defender"] = False
        with self.assertRaises(ValueError):
            flow.read(data, cfg)
