"""The re-aimed gesture must work without opponent commands, identification or true custody."""

import unittest
from types import SimpleNamespace

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and torch") from exc

from research.duel import impulse, gesture, motion, rating, rounds


class Impulse(unittest.TestCase):
    def test_paths_use_current_sensor_input_only(self):
        torch.manual_seed(481)
        model = motion.Motion(65, 15).eval()
        response = model, tuple(np.float32(i) for i in (0, 1) * 3), {}
        o = np.zeros((2, 152), "f")
        o[:, 10] = [-1, 1]
        o[:, 14] = 1
        o[:, 17] = 2
        o[:, 24:26] = (0.0, 1.8)
        prior = np.tile(np.array([0, 40, 0], "f"), (2, 1))
        order = np.zeros((2, 8), "f")
        order[:, 5:] = prior
        x, u = impulse.features(o, prior, order, np.zeros(2, dtype=int), response)
        self.assertEqual(u.shape[:2], (2, len(gesture.ACTIONS)))
        self.assertTrue(torch.isfinite(u).all())
        o[:, 92:] = 100
        x2, u2 = impulse.features(o, prior, order, np.zeros(2, dtype=int), response)
        torch.testing.assert_close(x, x2)
        torch.testing.assert_close(u, u2)
        order[:, 7] = 8.0
        x2, u3 = impulse.features(o, prior, order, np.zeros(2, dtype=int), response)
        torch.testing.assert_close(x, x2)
        self.assertFalse(torch.allclose(u, u3))

    def test_gain_from_recovery_is_separate_from_loose_clear(self):
        y = np.zeros((1, 3, len(gesture.FIELDS)), "f")
        y[0, 1, gesture.FIELDS.index("ourCarry")] = 1.0
        y[0, 2, gesture.FIELDS.index("safeLoose")] = 1.0
        results = []
        for behind in (False, True):
            z = impulse.targets(y, np.array([2]), np.array([behind]))
            self.assertEqual(z[0, 0, 0], 0)
            self.assertGreater(z[0, 1, 0], z[0, 2, 0])
            results.append(z[0, 2, 0])
        self.assertGreater(results[1], results[0])
        y[0, 0, gesture.FIELDS.index("safeLoose")] = 1
        y[0, 0, gesture.FIELDS.index("ourCarry")] = 1
        cards = impulse.grade(y, np.array([1]), np.array([True]))
        self.assertEqual(cards["before"]["combined"], 1.0)
        self.assertEqual(cards["delta"]["combined"], 0.0)

    def test_behind_requires_a_net_gain_and_no_loss_of_controlled_recovers(self):
        d = {k: 1.0 for k in ("combined", "moving", "clear", "margin", "recover")}
        d["against"] = 0
        r = {k: dict(delta=d.copy()) for k in ("defend", "behind", "carry")}
        self.assertTrue(impulse.qualify(r)["defend"])
        for key, value in (
            ("combined", 0),
            ("recover", -1),
            ("clear", -1),
            ("against", 1),
            ("margin", 0),
        ):
            r["behind"]["delta"] = dict(d, **{key: value})
            self.assertEqual(impulse.qualify(r), dict(carry=True, defend=False))

    def test_identity_anchor_survives_reload(self):
        torch.manual_seed(182)
        x = torch.randn(8, 3)
        k = torch.randn(8, 6, 4)
        y = torch.randn(8, 6, 2)
        lesson = rating.Lesson(x, k, y, torch.arange(8), torch.ones(8, dtype=torch.bool), 458)
        lesson.nets = [rating.Rating(**lesson.config).eval() for _ in range(3)]
        cfg = dict(config=lesson.config, count=3, threshold=0.0001, penalty=0.1, centered=True)
        results = lesson.rate()
        chosen, value = rating.choices(results - results[:, :, :1], cfg["threshold"], cfg["penalty"])
        pick = rating.unpack(lesson.pack("impact"), "impact", cfg)
        a, b = pick(x.numpy(), k.numpy())
        torch.testing.assert_close(a, chosen)
        torch.testing.assert_close(b, value)
        self.assertTrue((b >= 0).all())

    def test_skill_stays_off_on_defence_and_ends_on_turnover(self):
        player = impulse.Grip((lambda *a: (4, 0.8), dict(carry=True, contest=False)))
        o = np.zeros((1, 152), "f")
        o[0, 10] = 1
        prior = np.zeros((1, 8), "f")
        belief = np.zeros((1, 21), "f")
        belief[0, 2] = 1
        blank = SimpleNamespace()
        for _ in range(3):
            self.assertIs(player.act(o, prior, prior, belief, blank), prior)
        belief[0, :3] = [0.02, 0.9, 0.08]
        changed = player.act(o, prior, prior, belief, blank)
        self.assertNotEqual(changed[0, 7], prior[0, 7])
        belief[0, :3] = [0, 0, 1]
        self.assertIs(player.act(o, changed, prior, belief, blank), prior)
        self.assertIsNone(player.remaining)
        player.reset()
        self.assertEqual(player.clock, 0)

    def test_report_first_changed_input(self):
        read = np.zeros((7, 85))
        read[5, 57:61] = [3, 0.8, 1, 1]
        prefix = dict(decision=4, change=True, early=False)
        q = rounds.decisions(read, prefix)
        self.assertTrue(prefix["early"])
        self.assertEqual(q["wrist"], 1)
        self.assertEqual(q["first"], 5)
