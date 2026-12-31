import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import contrast as c, spar


class Outcomes(unittest.TestCase):
    def test_reset(self):
        value = c.outcome(np.array([1, 2, 30]), np.array([0.91] * 3), np.array([0, 1, 1], bool), 0.91)
        span = 0.2 / np.array(c.WINDOWS)
        integral = -np.expm1(-span) / span
        np.testing.assert_allclose(value[0], (1 + 2 * np.exp(-span)) * integral)
        np.testing.assert_allclose(value[1], 2 * integral)
        np.testing.assert_allclose(value[2], 30 * integral)

    def test_split_interval_same_credit(self):
        a = c.outcome(np.ones(1), np.full(1, 0.91), np.array([1], bool), 0.91)
        b = c.outcome(np.full(2, 0.5), np.full(2, np.sqrt(0.91)), np.array([0, 1], bool), 0.91)
        np.testing.assert_allclose(a[0], b[0])

    def test_no_bleeding_from_next_seat(self):
        with self.assertRaises(ValueError):
            c.outcome(np.ones(3), np.full(3, 0.91), np.array([True, True, False]), 0.91)


class Treatment(unittest.TestCase):
    def test_inactive_draw_is_zero(self):
        score = torch.tensor(spar.prior()[None])
        act = torch.zeros((1, 3), dtype=torch.long)
        mask = torch.tensor([[True, True, False]])
        p, d = c.design(score, act, mask)
        self.assertAlmostEqual(p[0, 0].item(), 0.46, 6)
        self.assertTrue((d[:, 9:] == 0).all())
        self.assertTrue(torch.allclose(d[:, 0], torch.tensor([0.54]), atol=1e-6))
        self.assertAlmostEqual(float(d.sum()), 0, 6)

    def test_known_draws_remove_wrong_forecast(self):
        # 4 options, probabilities .5, .2, .2, .1. Target option 2 improves by 0.6.
        n = 10
        score = torch.zeros(n, c.COUNT)
        score[:, :4] = torch.tensor([0.5, 0.2, 0.2, 0.1]).log()
        act = torch.zeros((n, 3), dtype=torch.long)
        act[:, 0] = torch.tensor([0] * 5 + [1, 1, 2, 2, 3])
        mask = torch.ones((n, 3), dtype=torch.bool)
        p, d = c.design(score, act, mask)
        obs = torch.tensor([0.4, 0.1, 1.0, 0.9])[act[:, 0], None].expand(-1, 3)
        # Deliberately wrong direction for the effect and wrong baseline.
        bad = torch.zeros(n, c.COUNT, 3)
        bad[:, 2] = -0.25
        got = c.estimate(
            bad, torch.full((n, 3), 0.2), d, p, act, obs, torch.full((n,), 2), torch.ones(n)
        )
        self.assertAlmostEqual(got["corrected"].mean().item(), 0.6, 6)
        self.assertAlmostEqual(got["raw"].mean().item(), 0.6, 6)
        self.assertAlmostEqual(got["prediction"].mean().item(), -0.25, 6)

    def test_no_action_for_too_little_support(self):
        p = torch.full((1, c.COUNT), 0.2)
        p[0, 11] = 0.005
        values = torch.zeros(1, c.COUNT, 3)
        v = torch.ones(1, 3)
        a = torch.tensor([[0, 0, 2]])
        out = c.estimate(values, v, torch.zeros_like(p), p, a, v, torch.tensor([11]), torch.ones(1))
        self.assertFalse(out["eligible"].any())

    def test_single_confident_choice_and_mask(self):
        fits = torch.zeros(2, 4, c.COUNT)
        fits[0, 0, 1] = 0.5
        fits[:, 1:, 1] = 0.02
        fits[:, 1:, 11] = 0.05
        choices = c.recommend(
            fits, torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 0], [0, 0, 0]], dtype=torch.bool), 0.01
        )
        self.assertEqual(choices.tolist(), [0, 11, 1, 0])

    def test_model_round_trip(self):
        cfg = dict(
            stride=spar.SPAN,
            sizes=list(spar.SIZES),
            inputs=spar.INPUT,
            mode="both",
            voters=2,
            threshold=0.01,
            algorithm="contrast-1",
        )
        m = c.restore(cfg).eval()
        with torch.no_grad():
            for f in m.fits:
                f.delta[-1].bias[3 * 6 : 3 * 7].fill_(0.3)
        v = spar.read(spar.weights(m), cfg)[0]
        x = torch.zeros(1, spar.INPUT)
        with torch.inference_mode():
            self.assertEqual(spar.take(v.decide(x, [True, True, True])[0].numpy()), [0, 2, 0])
            self.assertEqual(spar.take(v.decide(x, [False, False, True])[0].numpy()), [0, 0, 0])
