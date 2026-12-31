"""Validate both the information boundary and actual consequences of a check."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy and PyTorch") from exc

from research.duel import angle, guardplay, mind, pressure, rating, stride, entry


class Protect(unittest.TestCase):
    def test_inputs_end_before_the_counterfactual(self):
        count = 28
        o = np.zeros((2, count, 152), "f")
        o[..., 10] = 1
        o[..., 14] = 1
        o[..., 16] = o[..., 17] = 1
        d = dict(
            valid=np.ones((2, count), bool),
            row=np.array([[1, 1, 0], [1, 1, 5]]),
            controls=np.zeros((2, count, 2, 8), "f"),
            owner=np.zeros((2, count), int),
            touch=np.zeros((2, count, 4), bool),
        )
        width = mind.perception(o, o, o).shape[-1]
        eye = (mind.Reader(width).eval(), np.zeros(width, "f"), np.ones(width, "f"), None)

        def make():
            return pressure.batch(o, o[::-1], d, eye, "cpu")

        old = make()
        self.assertEqual(old["x"].shape, (2, 210))
        # The delayed vector at t+3 still matches the current blade.
        o[1, 9, 24] = 1.0
        o[0, 12, 86] = -1.0
        d["owner"][0, 4:10] = 1
        d["touch"][1, 5, 2] = True
        d["controls"][:, 3, 1, :5] = 1.0
        new = make()

        def scaled(z):
            return pressure.scaled(torch.from_numpy(z["x"]), 0.0, 1.0)

        torch.testing.assert_close(scaled(old), scaled(new))
        self.assertEqual(new["y"][0, 0, pressure.FIELDS.index("keep")], 1)
        self.assertEqual(new["y"][0, 0, pressure.FIELDS.index("rivalTouch")], 1)
        self.assertEqual(new["y"][0, 0, pressure.FIELDS.index("nextTouch")], 0)
        np.testing.assert_allclose(new["gap"][0, 0], [-1, 1])

    def test_weighted_decision_reloads_with_its_skater(self):
        predictor = pressure.Pressure(width=8, latent=6)
        skate = stride.Stride(width=8)
        bundle = predictor, torch.zeros(210), torch.ones(210)
        torch.manual_seed(120)
        raw = torch.randn(11, 210) * 0.01
        raw[:, 69 + 34] = 0.75
        with torch.no_grad():
            x, options = guardplay.feature_set(raw, skate, bundle, True)
            blind, quiet = guardplay.feature_set(raw, skate, bundle, False)
        self.assertEqual(options.shape[1], len(entry.STEPS))
        self.assertEqual(x.shape, blind.shape)
        self.assertEqual(options.shape, quiet.shape)
        self.assertEqual(torch.count_nonzero(blind[:, 210:]), 0)
        self.assertTrue(torch.isfinite(x).all() and torch.isfinite(options).all())
        q = torch.arange(len(x))
        book = rating.Lesson(x, options, torch.zeros(len(x), len(entry.STEPS), 3), q, q < 10, 92)
        book.nets = [rating.Rating(**book.config).eval()]
        params = dict(
            passed=True,
            carrying=True,
            architecture="pressure",
            forecast=predictor.cfg,
            skate=skate.cfg,
            config=book.config,
            count=1,
            threshold=0.0,
            penalty=0.45,
        )
        packed = {
            **book.pack("entry.line"),
            **mind.arrays(skate, "entry.motion."),
            **mind.arrays(predictor, "entry.forecast."),
            "entry.forecast.mu": np.zeros(210, "f"),
            "entry.forecast.sd": np.ones(210, "f"),
        }
        choose = angle.load(packed, params, True)
        idx, val = rating.choices(book.rate(), 0.0, 0.45)
        for i in (0, 3):
            a, b = choose(raw[i].numpy())
            self.assertEqual(a, int(idx[i]))
            self.assertAlmostEqual(b, float(val[i]), places=5)
        with self.assertRaises(ValueError):
            angle.load(packed, params, False)

    def test_clear_cost_is_separate_from_keeping_the_puck(self):
        labels = guardplay.LABELS
        y = np.zeros((2, 3, len(labels)), "f")
        y[:, :, labels.index("duration")] = 100
        y[:, 1, labels.index("taken")] = 1
        y[:, 1, labels.index("lost")] = 1
        y[:, 2, labels.index("pressureMoves")] = 1
        y[:, 2, labels.index("own")] = 1
        d = guardplay.values(y)
        self.assertTrue((d[:, 1, 0] < 0).all() and (d[:, 2, 0] > 0).all())
        a = guardplay.results(y, d, np.array([0, 2]), np.ones(2, bool))
        self.assertEqual(a["pressureMoves"], [0.0, 1.0])
        self.assertEqual(a["margin"], 1.0)
        self.assertFalse(guardplay.passed(a))
