"""A real case, using the public Drive observations without a game install."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from phl_brains import FIELDS
    from examples.craft.forward import LIMIT, STEP
    from examples.drive import check, choose
    from examples.snap import compare, release
    from examples.snap.player import Snap, SHOT, LOAD, AXES


@unittest.skipIf(np is None, "Requires NumPy")
class SnapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.player = Snap(drill=True)
        cls.cases = check.data()

    def test_ranking_and_independent_rows(self):
        a = self.player
        self.assertEqual([len(a.stroke.nets), len(a.clock)], [5, 6])
        o = self.cases["obs"][:4].copy()
        u = np.stack([choose.offer(x)[:8] for x in o])
        w = np.zeros(4, "f")
        args = (a.base, a.clock, a.strike)
        outputs = release.rank(o, u, w, *args)
        self.assertEqual(outputs.argmax(1).tolist(), [4, 4, 4, 2])
        np.testing.assert_allclose(release.rank(o[::-1], u[::-1], w, *args), outputs[::-1], atol=2e-5)
        np.testing.assert_allclose(release.rank(o[:1], u[:1, 5:], w[:1], *args), outputs[:1, 5:], atol=2e-5)
        for obs, arm, turn in [(o[:, :159], u, w), (o, u[:, :, :12], w), (o, u, w[:3])]:
            with self.assertRaises(ValueError):
                release.rank(obs, arm, turn, *args)
        np.testing.assert_array_equal(o, self.cases["obs"][:4])

    def test_mean_of_three_then_four_substeps(self):
        o = np.zeros((1, 160), "f")
        o[0, 157:] = [0, 15, -8]
        u = np.full((1, 2, 13, 3), [1, 27, 16], dtype="f")
        u[:, :, 1:] = [2, 19, 0]
        held, delta = release.filtered(o, u, 0)
        smooth, d = release.filtered(o, u, 2)
        np.testing.assert_array_equal(held, u)
        np.testing.assert_array_equal(delta, d)
        np.testing.assert_allclose(smooth[0, 0, :2], [[1, 23, 8], [2, 22, 6]], atol=1e-5)
        np.testing.assert_array_equal(smooth[:, :, 2:], u[:, :, 2:])

    def test_load_swing_restart_and_limits(self):
        start = self.cases["offset"][3]
        obs = self.cases["obs"][start : start + 18]
        x = [dict(zip(FIELDS, v.tolist(), strict=True)) for v in obs]
        first = self.player.step(x[0])
        self.assertIn(LOAD, first.fired)
        old = obs[0, 157:]
        memory = None
        fired = []
        for j, row in enumerate(x):
            a = self.player.step(row, memory) if memory is not None else first
            shot = SHOT in a.fired
            if shot:
                fired.append(j)
                self.assertNotIn(LOAD, a.fired)
            new = np.asarray([a.controls[k] for k in AXES])
            self.assertTrue(np.isfinite(new).all())
            self.assertTrue((abs(new - old) <= (STEP if shot else LIMIT) + 1e-5).all())
            old, memory = new, a.memory
        self.assertEqual(fired[0], 6)
        self.assertEqual(self.player.step(x[0]), first)
        with self.assertRaises(ValueError):
            self.player.step(x[0], memory[:-1])

    def test_only_known_timings(self):
        with self.assertRaises(ValueError):
            compare.load("custom")


if __name__ == "__main__":
    unittest.main()
