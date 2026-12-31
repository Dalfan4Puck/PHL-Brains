"""Poke markers are labels for a lesson, never player inputs."""

from pathlib import Path
import unittest
import tempfile

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy") from exc
from research.duel import compete, lead, under

try:
    import torch
    from research.duel import forecast
except ImportError:
    torch = None


class Frame(unittest.TestCase):
    def test_forward_cue_in_metres_and_without_orientation_bias(self):
        x = np.zeros((2, 152), "f")
        x[:, 15] = 1
        x[:, 19] = 3
        x[:, 24] = 1.6
        x[:, 27] = -3
        x[:, 86] = 3
        x[:, 84] = -6
        x[1] *= -1
        np.testing.assert_allclose(lead.gap(x), [0.7, 0.7], atol=1e-6)
        x[:, :15] = 9
        x[:, 88:] = 11
        np.testing.assert_allclose(lead.gap(x), [0.7, 0.7], atol=1e-6)

    def test_same_decision_on_the_boundary_has_not_seen_hit(self):
        self.assertEqual(lead.timebase(96)[93], 310)
        for t in range(0, 850):
            c = lead.timebase(270)
            k = np.searchsorted(c, t, side="right")
            self.assertTrue(c[k - 1] <= t < c[k])
            self.assertTrue(t + 11 <= c[k + 3] <= t + 14)

    def test_delayed_role_and_first_return(self):
        markers = {
            "defender": {"hits": [dict(tick=252, beaten=True), dict(tick=900, beaten=True)]},
            "carrier": {"control": [[220, 252], [267, 278]]},
        }
        row = dict(meta={"carrier": 5}, events=markers, ticks=901)
        with tempfile.TemporaryDirectory() as s:
            r = np.zeros((271, 3), "f")
            r[:, 1] = 0.25
            np.savez(Path(s) / "views.npz", obs=np.zeros((271, 2, 152), "f"), read_0=r, read_1=r * 3)
            (a,) = lead.data(Path(s), row)
        self.assertEqual([a[k] for k in ("first", "second", "through", "returned")], [76, 79, 262, 15])
        self.assertEqual(a["defender"]["own"], [0.25, 0.25])
        self.assertFalse(a["denial"])

    def test_poke_timing_and_role(self):
        labels = np.zeros((2, 160, 5), bool)
        labels[1, :38, 0] = True
        labels[0, 38, 1] = True
        labels[0, 39:110, 0] = True
        y, p = compete.window(labels, np.array([48, 49, 50, 51, 52, 53]))
        np.testing.assert_array_equal(p[0], [False, False, True, False, False, False])
        self.assertFalse(p[1].any())
        self.assertTrue((y[0, :, 0] == 1).all())
        self.assertTrue((y[1, :, 1] == 1).all())
        labels[0, 53:, 0] = False
        labels[1, 53, 0] = True
        y, p = compete.window(labels, np.array([50]))
        self.assertTrue(p[0, 0])
        self.assertEqual(y[0, 0, 0], 0)
        labels[0, 52, 0] = False
        labels[1, 52, 0] = True
        self.assertFalse(compete.window(labels, np.array([50]))[1][0, 0])

    def test_auc_ties(self):
        self.assertEqual(lead.auc(np.array([True, False, False]), np.array([0.5, 0.5, 0.1])), 0.75)
        self.assertIsNone(lead.auc(np.array([True]), np.zeros(1)))

    def test_moving_control_after_crossing_and_censoring(self):
        own = np.ones(103, bool)
        pressure = np.arange(103) <= 37
        events = list(under.classify(own, pressure, ~pressure, [(1, 37), (41, 74)]))
        self.assertEqual(
            under.totals(events), dict(moves=2, during=1, nearby=2, withHalf=1, kept=1, clear=1)
        )
        own[59] = False
        (event,) = under.classify(own, pressure, ~pressure, [(1, 37)])
        self.assertFalse(event["out"])
        with self.assertRaises(ValueError):
            list(under.classify(own, pressure, ~pressure, [(51, 68)]))

    @unittest.skipIf(torch is None, "Needs PyTorch")
    def test_feature_cue_and_masks_are_separate(self):
        o = np.zeros((1, 152), "f")
        o[:, 10] = 1
        o[:, 15] = 1
        o[:, 86] = 4
        prev = o.copy()
        prev[:, 86] = 2
        now = np.array([[0.01, 0.83, 0.16]], "f")
        x = compete.features(o, o, prev, now, now, now)
        self.assertEqual(x.shape[1], forecast.WIDTH)
        np.testing.assert_allclose(x[0, -4:], [2, 0, 2, 0])
        before = torch.from_numpy(x)
        q = forecast.active(before, "space")
        self.assertTrue(q[:, -4:].eq(0).all())
        self.assertEqual(float(before[0, -4]), 2.0)
        self.assertFalse(forecast.active(before, "reader")[:, 9:].any())
