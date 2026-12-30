"""No game or weights needed. Check which information reaches the handoff."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace


@unittest.skipUnless(find_spec("numpy"), "Uses NumPy")
class HandoffTests(unittest.TestCase):
    @staticmethod
    def model():
        import numpy as np

        from research.response.handoff import DIMS

        net = {"mean": np.zeros(86, "f"), "std": np.ones(86, "f")}
        for k, (a, b) in enumerate(zip(DIMS[:-1], DIMS[1:], strict=True)):
            net[f"w{k}"] = np.zeros((4, b, a), "f")
            net[f"b{k}"] = np.zeros((4, b), "f")
        return net

    def test_saved_tensors(self):
        import numpy as np

        from research.response import handoff as h

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / h.WEIGHT[0]
            net = self.model()
            np.savez_compressed(p, **net)
            with self.assertRaises(ValueError):
                h.load(tmp)
            f = h.load(tmp, custom=p)
            np.testing.assert_allclose(h.estimate(f, np.zeros((1, 86), "f")), 0.5)
            for bad in [
                {"std": np.zeros(86, "f")},
                {"b0": np.zeros((3, 128), "f")},
                {"std": np.full(86, np.nan, "f")},
            ]:
                np.savez_compressed(p, **(net | bad))
                with self.assertRaises(ValueError):
                    h.load(tmp, custom=p)

    def test_mirrored_action(self):
        import numpy as np

        from research.response.handoff import actions

        old = np.array([[1, 1, 0, 0, 1, 2, 45, 39], [-1, 1, 0, 0, 1, -2, 45, -39]], "f")
        new = old.copy()
        new[:, 7] *= 0.9
        f = actions(
            np.zeros((2, 49)), np.zeros((2, 2)), new, old, np.array([1, -1]), np.ones(2), np.zeros(2)
        )
        self.assertEqual(f.shape, (2, 86))
        np.testing.assert_allclose(f[0], f[1])
        new[0, 7] *= -1
        g = actions(
            np.zeros((2, 49)), np.zeros((2, 2)), new, old, np.array([1, -1]), np.ones(2), np.zeros(2)
        )
        self.assertGreater(np.linalg.norm(f - g), 1)

    def test_stay_ask_or_release(self):
        import numpy as np

        from research.response.handoff import handoff

        p = np.zeros(10)
        p[5], p[6] = 0.8, 0.6
        self.assertFalse(handoff(p, False))
        self.assertTrue(handoff(p, True))
        p[6] = 0.92
        self.assertTrue(handoff(p, False))
        p[7] = 0.3
        self.assertFalse(handoff(p, True))

    def test_recovery_on_miss_and_reset(self):
        import numpy as np

        from research.response.handoff import _Choice

        class Base:
            def clear(self):
                self.firm = 0
                self.heading = np.array([0.0, 1.0])
                self.prev = np.zeros(3, "f")

            def adjust(self, o, u):
                u[6] = 62.0

        class Example(_Choice, Base):
            pass

        player = Example.__new__(Example)
        player.net = self.model()
        player.net["b3"][:, 6] = 8.0
        player.net["b3"][:, 7] = -8.0
        player.base = SimpleNamespace(own=np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 25.0, 31.0]))
        player.clear()
        player.dh = 0.0
        o = np.zeros(160, "f")
        o[[2, 10, 14, 16, 25, 40]] = [6.0, 1.0, 1.0, 1.5, 1.6, 1.0]
        u = np.zeros(8, "f")
        player.firm = 9
        player.adjust(o, u)
        self.assertTrue(player.live)
        np.testing.assert_array_equal(u[5:], player.base.own[5:])
        self.assertEqual(player.chosen, 1)
        for field, value in [(40, 0.0), (2, 0.1)]:
            past = o[field]
            o[field] = value
            player.adjust(o, u)
            self.assertFalse(player.live)
            self.assertEqual(u[6], 62.0)
            o[field] = past
        player.in_stroke = True
        player.adjust(o, u)
        self.assertEqual(u[6], 62.0)
        player.clear()
        self.assertEqual((player.chosen, player.eligible, len(player.signals)), (0, 0, 0))
        self.assertFalse(player.live)

    def test_advance_is_time_weighted(self):
        from research.response.handoff_pairs import summary

        s = summary([(30, 4.0, 2, 1), (90, -2.0, 0, 0)])
        self.assertEqual(s["mps"], 0.5)
        self.assertEqual(s["taken"], 1)
        self.assertIsNone(summary([(0, 0.0, 0, 0)])["mps"])

    def test_no_evaluation_game_in_fit(self):
        from research.response.fit_handoff import TRAIN, VAL

        self.assertFalse(set(TRAIN) & set(VAL))
        self.assertFalse(set(TRAIN + VAL) & set(range(85, 90)))
        self.assertTrue(all(1 <= k <= 104 for k in TRAIN + VAL))
