"""Regression cases for the optional human-motion prior. No game files or weights."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace


@unittest.skipUnless(find_spec("numpy"), "Uses NumPy")
class TestMotion(unittest.TestCase):
    @staticmethod
    def fixture():
        import numpy as np

        o = np.zeros(152, "f")
        o[2:5] = [5, 0.1, 5]
        o[10] = 1
        o[14] = 1
        o[15:19] = [0.28, 1.9, 1.93, 0.074]
        o[19:21] = [2, 5]
        o[24:29] = [0.12, 1.85, 0.06, 0.25, 5]
        o[36] = 7
        o[40] = 1
        o[82] = 3
        o[88] = 2
        return o

    @staticmethod
    def model():
        # Small deterministic array fixture. Two path families and no learned data.
        import numpy as np

        rng = np.random.default_rng(1774)
        m = dict(
            mean=np.zeros(49, "f"),
            std=np.ones(49, "f"),
            centres=np.zeros((2, 15), "f"),
            scale=np.ones(15, "f"),
        )
        for i, (a, b) in enumerate(((49, 6), (6, 6), (6, 6), (6, 32))):
            m[f"w{i}"] = rng.normal(0, 0.28, (b, a)).astype("f")
            m[f"b{i}"] = rng.normal(0, 0.12, b).astype("f")
        m["weight"] = rng.normal(0, 0.10, (59, 18)).astype("f")
        return m

    def test_observation_changes_motion_and_ignores_clock(self):
        import numpy as np

        from research.response.motion import from_eye, predict

        o = self.fixture()
        m = self.model()
        self.assertEqual(from_eye(o, 0.1).shape, (1, 49))
        p, y = predict(m, o, 0.1)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
        o[:2] = [11.0, 19.0]
        np.testing.assert_array_equal(p, predict(m, o, 0.1)[0])
        for ix in (15, 19, 24, 27, 82, 88):
            v = o.copy()
            v[ix] -= 1.0
            self.assertGreater(np.max(np.abs(y - predict(m, v, 0.1)[1])), 1e-6)

    def test_handedness_and_rate_limits(self):
        import numpy as np

        from research.response.motion import proposals

        p = np.array([1, 43, 15], "f")
        rate = np.array([0.2, 1, -3, 0.15], "f")
        q = self.fixture()
        net = self.model()
        pos, prob, mu = proposals(net, q, 0.2, p, rate)
        q[[3, 10, 13, 15, 19, 24, 27]] *= -1
        sign = np.array([-1.0, 1.0, -1.0], "f")
        neg, r, v = proposals(net, q, -0.2, p * sign, rate * np.r_[sign, 1.0])
        self.assertEqual(pos.shape, (2, 9, 3))
        np.testing.assert_allclose(neg * sign, pos, atol=0.0001)
        np.testing.assert_allclose(r, prob)
        np.testing.assert_allclose(v, mu)
        step = np.diff(pos, axis=1, prepend=np.broadcast_to(p, (2, 1, 3)))
        self.assertTrue((abs(step) <= [1.0001, 9.5001, 16.8001]).all())

    def test_guard_does_not_override_a_shot_or_a_first_reception(self):
        from research.response.motion import Motion

        model = SimpleNamespace(firm=4, in_stroke=True)
        o = self.fixture()
        self.assertIsNone(Motion.motion_options(model, o, None, 0))
        model.in_stroke = False
        model.firm = 3
        self.assertIsNone(Motion.motion_options(model, o, None, 0))
        model.firm = 6
        o[40] = 0.0
        self.assertIsNone(Motion.motion_options(model, o, None, 0))

    def test_motion_resets_per_shift(self):
        from research.response.motion import Motion

        arm = Motion.__new__(Motion)
        arm.bh = 0.3
        arm.motion = 117
        arm.clear()
        self.assertIsNone(arm.bh)
        self.assertEqual(
            (arm.bv, arm.motion, arm.eligible, arm.reranked), (0.0, 0, 0, 0)
        )

    def test_bad_weights_and_stats_are_rejected(self):
        import numpy as np

        from research.response.motion import load_motion
        from research.response.motion_fit import inverse

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "motion1.npz").write_bytes(b"not a model")
            with self.assertRaises(ValueError):
                load_motion(folder)
            file = folder / "s.npz"
            np.savez(
                file,
                sd=np.ones(59),
                xtx=np.eye(59),
                xty=np.ones((59, 18)),
                count=np.array(10),
            )
            np.testing.assert_allclose(inverse(file, ridge=0.1), 0.5)
            with self.assertRaises(ValueError):
                inverse(file, ridge=0)
            np.savez(
                file,
                sd=np.zeros(59),
                xtx=np.eye(59),
                xty=np.ones((59, 18)),
                count=np.array(10),
            )
            with self.assertRaises(ValueError):
                inverse(file)

    def test_only_compatible_refits_can_be_used(self):
        import numpy as np

        from research.response.motion_pairs import fitted

        m = self.model()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            net = {k: a for k, a in m.items() if k != "weight"}
            np.savez(folder / "motion1.npz", **net)
            np.savez(folder / "inverse1.npz", weight=m["weight"])
            result = fitted(folder, m)
            for name, a in m.items():
                np.testing.assert_array_equal(result[name], a)
            for bad in (np.zeros_like(m["std"]), m["std"] * np.nan, m["std"][:-1]):
                np.savez(folder / "motion1.npz", **dict(net, std=bad))
                with self.assertRaises(ValueError):
                    fitted(folder, m)

    def test_training_rejects_games_outside_its_sample(self):
        from research.response.motion_fit import data

        for i in [0, 41, 113, 130]:
            with self.assertRaises(ValueError):
                list(data(i))


if __name__ == "__main__":
    unittest.main()
