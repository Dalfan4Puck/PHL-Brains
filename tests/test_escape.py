"""The player gets one eye. The teacher can measure both continuations."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy and PyTorch") from exc

from research.duel import avoid, cuts, entry, escape, turns, steering, separation, stride


def scene():
    o = np.zeros((1, 152), "f")
    o[:, 4] = 6
    o[:, 2] = 6
    o[:, 5] = 0.8
    o[:, 10] = 1
    o[:, 14] = 1
    o[:, 15:17] = [0, 2.0]
    o[:, 17] = 2.0
    o[:, 20] = 6
    o[:, 24:26] = [0.25, 2.0]
    o[:, 29] = 0.25
    o[:, 30:32] = [0, 35]
    o[:, 33:35] = [0, -45]
    o[:, 36] = 10
    o[:, 37] = 1.0
    o[:, 80:82] = [0.5, 7]
    o[:, 82] = 7
    o[:, 85] = -4
    o[:, 86:88] = [0.2, 5.4]
    b = np.zeros((1, 11), "f")
    b[:, 1] = 0.8
    return o, b


class FromPressure(unittest.TestCase):
    def test_blind_has_no_delayed_rival(self):
        a, _ = scene()
        prior = a.copy()
        x = separation.inputs(a, a, prior)
        self.assertEqual(x.shape, (1, 125))
        rival = a.copy()
        rival[:, 80:88] += 0.8
        changed = separation.inputs(rival, rival, rival)
        self.assertFalse(np.array_equal(x, changed))
        with torch.no_grad():
            m = cuts.Change(width=32).eval()
            z = torch.from_numpy(np.stack([x[0], changed[0]]))
            q = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
            masked = m(z, q, 0.0)
            torch.testing.assert_close(masked[0], masked[1])
            self.assertFalse(torch.equal(m(z, q, 1.0)[0], m(z, q, 1.0)[1]))
            self.assertTrue(torch.equal(z[0] * m.mask, z[1] * m.mask))

    def test_early_turn_then_puck_goes_to_them(self):
        o, b = scene()
        u = np.zeros((4, 8), "f")
        u[0, 5:] = [-1, 18.0, 11.0]
        bot = escape.Options(lambda x: (1, 0.4))
        for _ in range(escape.EYES):
            bot.act(o, o, o, b, u)
        self.assertIsNone(bot.first)
        a = u.copy()
        bot.act(o, o, o, b, u)
        self.assertEqual(bot.first[0], 3)
        np.testing.assert_array_equal(u[0, :5], entry.STEPS[1])
        np.testing.assert_array_equal(u[:, 5:], a[:, 5:])
        self.assertFalse(u[1:].any())
        b[0, 1:3] = [0.18, 0.69]
        bot.act(o, o, o, b, a)
        self.assertFalse(a[:, :5].any())
        self.assertEqual(bot.cycle, 0)
        bot.reset()
        self.assertIsNone(bot.first)
        self.assertFalse(bot.t)

    def test_stick_hand_reflects_first_key_only(self):
        o, b = scene()
        o[0, 10] = -1
        w = np.zeros((1, 8), "f")
        bot = escape.Options(lambda x: (1, 0.4), once=True)
        for _ in range(4):
            bot.act(o, o, o, b, w)
        np.testing.assert_array_equal(w[0, :5], [1, 1, 1, 0, 0])
        self.assertEqual(bot.changes, 1)
        for _ in range(50):
            bot.act(o, o, o, b, w)
        self.assertFalse(bot.cycle)
        self.assertFalse(bot.output[-1])

    def test_projection_has_distinct_skates(self):
        o, b = scene()
        k = np.zeros((1, 8), "f")
        k[:, 0:2] = [1, 1]
        hit = escape.readout(o, o, o, b, k)
        self.assertEqual(hit.shape, (141,))
        np.testing.assert_array_equal(hit[125:130], k[0, :5])
        np.testing.assert_allclose(hit[84:87], o[0, 5:8])
        np.testing.assert_allclose(hit[107:109] * 5, [0.5, 6.6])
        with torch.inference_mode():
            x, key = avoid.project(torch.tensor(hit[None]), stride.Stride().eval())
        self.assertEqual(key.shape[:2], (1, len(escape.ACTIONS)))
        self.assertTrue(torch.isfinite(x).all() and torch.isfinite(key).all())
        np.testing.assert_array_equal(key[0, 0, :6], [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(key[0, 1:, :6][:, 1:], escape.ACTIONS[1:])
        o[0, 85] = 12.0
        self.assertFalse(escape.pressure(o, b))

    def test_rival_preserves_strafe_without_evidence(self):
        o, b = scene()
        b[0, 1:3] = [0, 0.9]

        class Stub:
            def __call__(self, z, role, visible):
                y = torch.zeros((2, 4, 9))
                y[:, :, 0] = 4.0
                if self.mode:
                    y[0, :, 0] = 0.0
                return y

        stub = Stub()
        stub.mode = False
        c = steering.Challenge([(stub, torch.zeros(125), torch.ones(125))])
        u = np.zeros((1, 8), "f")
        with torch.no_grad():
            for _ in range(4):
                c.act(o, o, o, b, u)
            self.assertEqual(u[0, 0], 0)
            stub.mode = True
            for _ in range(3):
                c.act(o, o, o, b, u)
            self.assertEqual(u[0, 0], -1)
            b[0, 1:3] = [0.94, 0.0]
            self.assertIsNone(c.act(o, o, o, b, u))
            self.assertIsNone(c.recent)

    def test_practice_pairs_hold_the_rival_fixed(self):
        from research.duel.turns import FIELDS as f

        s = np.zeros((10, turns.N + 1, 2, len(f)), "f")
        s[:, :, :, f.index("duration")] = 150
        s[:, 2, 1, f.index("own")] = 0.5
        s[:, 2, 1, f.index("escape")] = 1
        s[:, 2, 0, f.index("them")] = 0.5
        t = avoid.targets(s)
        self.assertTrue((t[:, 0] == 0).all())
        self.assertTrue((t[:, 2, 1, 0] > 0).all() and (t[:, 2, 0, 0] < 0).all())
        r = avoid.results(s, np.full(10, 2), np.ones(10, bool))
        self.assertEqual(r["old"]["margin"], -0.75)
        self.assertEqual(r["new"]["margin"], 0.75)
        self.assertTrue(avoid.qualifies(r))
        r["new"]["taken"][1] = 1
        self.assertFalse(avoid.qualifies(r))
