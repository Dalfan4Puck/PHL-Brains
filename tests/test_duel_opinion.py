"""A disagreement concerns who has the puck. It is never an order to move."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and torch") from exc

from research.duel import arbitrate, opinion, rating
from tests.test_wrist_choices import start


class Reader(unittest.TestCase):
    def test_both_readers_are_live_and_changes_expire(self):
        o, old, u = start()
        old[:, :3] = [0.1, 0.8, 0.1]
        other = np.array([[0.1, 0.3, 0.6]], "f")
        bot = arbitrate.Trust(lambda z: 1, once=True)
        for i in range(3):
            np.testing.assert_array_equal(bot.consult(o, o, o, old, other, u), old[:, :3])
        np.testing.assert_array_equal(bot.consult(o, o, o, old, other, u), other)
        self.assertEqual(bot.first[0], 3)
        saved = bot.first[1].copy()
        self.assertEqual(saved.shape, (arbitrate.SIZE,))
        other[0, 1:3] = [0.85, 0.05]
        for i in range(arbitrate.SPAN - 1):
            np.testing.assert_array_equal(bot.consult(o, o, o, old, other, u), other)
        np.testing.assert_array_equal(bot.first[1], saved)
        np.testing.assert_array_equal(bot.consult(o, o, o, old, other, u), old[:, :3])
        self.assertEqual(bot.changes, arbitrate.SPAN)
        bot.reset()
        self.assertEqual(bot.history, [])
        self.assertIsNone(bot.first)

    def test_never_gets_the_previous_assignment_or_opponent_controls(self):
        seen = []
        for ignored in (0.0, -1.0):
            bot = arbitrate.Trust(lambda z: 0)
            o, b, u = start()
            o[0, 0:2] = ignored
            o[0, 11:13] = ignored
            o[0, 92:] = ignored
            b[:, :3] = [0, 0, 1]
            for i in range(4):
                bot.consult(o, o, o, b, b[:, :3], u)
            self.assertIsNone(bot.first)
            bot.consult(o, o, o, b, np.array([[0.0, 1, 0]], "f"), u)
            seen.append(bot.first[1])
            self.assertEqual(bot.changes, 0)
        np.testing.assert_array_equal(*seen)

    def test_training_differences_are_measured_against_two_runs(self):
        y = np.zeros((3, 3, len(opinion.FIELDS)), "f")
        f = opinion.FIELDS.index
        y[:, :, f("clock")] = 150
        y[0, :, f("own")] = [0.38, 0.67, 0.42]
        y[1, -1, f("goal")] = -1
        y[2, 1, f("owner")] = 1
        np.testing.assert_array_equal(opinion.stable(y, np.zeros(3)), [True, False, False])
        z = opinion.targets(y)
        self.assertEqual(z.shape, (3, 2, 8))
        self.assertTrue((z[:, 0] == 0).all())
        self.assertAlmostEqual(z[0, 1, 1], 0.405, places=5)
        y[0, -1, f("them")] = 0.09
        self.assertFalse(opinion.stable(y, np.zeros(3)).any())

    def test_beats_both_static_choices_with_no_extra_goals(self):
        y = np.zeros((110, 3, len(opinion.FIELDS)), "f")
        f = opinion.FIELDS.index
        y[:, :, f("clock")] = 150
        y[:24, 1, f("own")] = 0.4
        y[24:, 1, f("them")] = 0.25
        mask = np.ones(len(y), bool)
        mixed = (np.arange(len(y)) < 24).astype(int)
        self.assertTrue(opinion.passes(opinion.report(y, mixed, mask)))
        self.assertFalse(opinion.passes(opinion.report(y, np.ones_like(mixed), mask)))
        y[0, 1, f("goal")] = -1
        self.assertFalse(opinion.passes(opinion.report(y, mixed, mask)))

    def test_instant_only_near_a_blade_then_immediate_reversion(self):
        o, old, u = start()
        old[:, :3] = [0.1, 0.1, 0.8]
        other = np.array([[0.05, 0.9, 0.05]], "f")
        bot = arbitrate.Trust(lambda x: 1, instant=True)
        o[0, 24:26] = o[0, 15:17] + [1.26, 0]
        for _ in range(5):
            np.testing.assert_array_equal(bot.consult(o, o, o, old, other, u), old[:, :3])
        close = o.copy()
        close[0, 24:26] = o[0, 15:17] + [1.2, 0]
        np.testing.assert_array_equal(bot.consult(o, close, o, old, other, u), other)
        self.assertEqual(bot.first[0], 5)
        for _ in range(arbitrate.SPAN - 1):
            np.testing.assert_array_equal(bot.consult(close, close, o, old, other, u), old[:, :3])
        self.assertEqual(bot.changes, 1)
        np.testing.assert_array_equal(bot.consult(close, close, o, old, other, u), other)

    def test_instant_guardrails(self):
        a = dict(margin=0.0, clean=6, danger=2, value=0.0, allowed=1, reversals=4)
        b = dict(a, margin=0.5, value=0.5, reversals=6)
        r = dict(n=100, changed=20, original=a, repeat=a, always=a, chosen=b)
        self.assertTrue(opinion.immediate_passes(r))
        for loss in (dict(clean=5), dict(danger=2.01), dict(reversals=7)):
            self.assertFalse(opinion.immediate_passes(dict(r, chosen={**b, **loss})))

    def test_roundtrip(self):
        x = torch.randn(18, arbitrate.SIZE)
        k = torch.from_numpy(opinion.keys(x.numpy()))
        y = torch.zeros(18, 2, 8)
        y[:, 1, 0] = 0.15
        g = torch.arange(len(x))
        fit = rating.Lesson(x, k, y, g, g < 16, 491)
        fit.fit(2, 5)
        cfg = dict(
            version=opinion.VERSION,
            info={"partial": False},
            try_in_practice=True,
            config=fit.config,
            count=2,
            threshold=0.01,
            penalty=0.48,
        )
        pred = rating.choices(fit.rate(), 0.01, 0.48)[0]
        pick = opinion.read(fit.pack(opinion.PREFIX), cfg)
        for state, value in zip(x.numpy(), pred, strict=True):
            self.assertEqual(pick(state), value.item())
        cfg["version"] = arbitrate.INSTANT
        with self.assertRaises(ValueError):
            opinion.read(fit.pack(opinion.PREFIX), cfg)
        cfg["info"]["models"] = [arbitrate.INSTANT, "rival"]
        control = arbitrate.Trust(opinion.read(fit.pack(opinion.PREFIX), cfg))
        self.assertTrue(control.instant)
        cfg["info"]["partial"] = True
        with self.assertRaises(ValueError):
            opinion.read(fit.pack(opinion.PREFIX), cfg)
