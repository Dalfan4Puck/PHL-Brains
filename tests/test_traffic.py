"""Export parity, coordinate frames and causality of the two Relay 8 networks."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from phl_brains.ctu import openings
    from phl_brains.ctu.geometry import body_axes
    from research.teamplay import replay, traffic as t


@unittest.skipIf(np is None, "Install NumPy")
class TrafficTest(unittest.TestCase):
    def test_original_models(self):
        # Utility reference from the original Torch models on a fictitious 60 cm step.
        o = openings.schedule(["D03"])[0]
        b = o.b[-1, 3][None]
        scene = t.scene(o.b[-4:-3])
        u = t.menu()[None]
        f = body_axes(b)[1][:, None, None]
        delta = u[..., :1] * t.right_axis(f) + u[..., 1:2] * f
        p = b[:, None, None, [4, 6]] + 0.6 * delta.cumsum(2)
        nose = np.broadcast_to(f, p.shape)
        x = t.features(b, scene, np.array([3]), u, p, nose, 0.10)
        self.assertEqual(x.shape, (1, 37, 10, 62))
        reference = [
            ("a", 8, [1.57740, 1.72666, 1.66759, 1.72162, 1.76807, 1.64359]),
            ("b", 33, [1.50695, 1.54280, 1.61813, 1.63369, 1.64410, 1.37312]),
        ]
        for model, best, values in reference:
            z = t.predict(x, part=model)
            scores = t.utility(z)
            np.testing.assert_allclose(scores[0, :6], values, atol=2e-5, rtol=0.0)
            self.assertEqual(scores.argmax(), best)
            other = x.copy()
            other[:, :, 6:] = 0.0
            np.testing.assert_allclose(t.predict(other, part=model)[:, :, :5], z[:, :, :5], atol=2e-6)
        with self.assertRaises(ValueError):
            t.features(b, scene, np.array([3]), u, p, nose, 0.01)

    def test_both_sides_and_hands(self):
        o = openings.schedule(["D03"])[0]
        for team, (views, roles) in enumerate(replay.fixture("5v5", "D03")):
            side = 1 - 2 * team
            delayed = t.scene(o.b[-4:-3])[0]
            for slot in np.flatnonzero(roles):
                k = slot + 5 * team
                me, others = t.visible(views[slot], (0.0, 0.0), 0.0)
                np.testing.assert_allclose(
                    me[0, [4, 6, 11, 13]], side * o.b[-1, k, [4, 6, 11, 13]], atol=2e-5
                )
                np.testing.assert_allclose(body_axes(me)[1][0], side * body_axes(o.b[-1])[1][k], atol=2e-5)
                self.assertEqual(np.count_nonzero(others[:, :, 0]), 9)
                for player in others[0, 1:]:
                    j = np.linalg.norm(delayed[:, 3:5] * side - player[3:5], axis=1).argmin()
                    self.assertNotEqual(k, j)
                    self.assertEqual(player[0], side * delayed[j, 0])
                    self.assertEqual(player[2], delayed[j, 2])
                    np.testing.assert_allclose(player[3:7], side * delayed[j, 3:7], atol=3e-5)
                    np.testing.assert_allclose(player[9:11], side * delayed[j, 9:11], atol=3e-5)

    def test_forecast(self):
        a, b = replay.fixture("4v1-g")
        for views, roles in (a, b):
            x = views[np.flatnonzero(roles)[0]]
            me, others = t.visible(x, (1, 0), -0.25)
            self.assertEqual(np.count_nonzero(others[:, :, 0]), 6)
            u = t.menu()
            routes = t.forecast(x, u, previous=(1, 0), spin=-0.25)
            for k in ("positions", "clear", "face"):
                self.assertEqual(routes[k].shape, (37, 9, 2))
            self.assertEqual(routes["values"].shape, (2, 37))
            est = routes["estimates"]
            self.assertEqual(est.shape, (37, 9, len(t.OUTPUT)))
            self.assertTrue(((est[..., 10:] >= 0) & (est[..., 10:] <= 1)).all())
            for v in routes.values():
                self.assertTrue(np.isfinite(v).all())
            np.testing.assert_allclose(np.linalg.norm(routes["face"], axis=-1), 1.0, atol=1e-6)
            zz = t.forecast(x, u[:2], previous=(1, 0), spin=-0.25)
            np.testing.assert_allclose(routes["values"][:, :2], zz["values"], atol=1e-4)
            u[0, 0, 3] = -0.1
            with self.assertRaises(ValueError):
                t.forecast(x, u)
            self.assertFalse(np.array_equal(t.menu(), u))
            with self.assertRaises(ValueError):
                t.forecast(np.zeros_like(x), t.menu())
            with self.assertRaises(ValueError):
                t.forecast(x, t.menu(), previous=(float("nan"), 0))
