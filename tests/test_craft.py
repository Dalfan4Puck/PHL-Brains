"""Closed-loop turns, time alignment and a limit on each wrist step."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.craft import pairs, wrist
    from phl_brains import FIELDS


@unittest.skipIf(np is None, "Requires NumPy")
class TurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = pairs.data()

    def test_factorial_design(self):
        d = self.d
        self.assertEqual(set(d["game"]), set(range(85, 90)))
        np.testing.assert_array_equal(
            d["test"], [(k, p, w) for k in range(4) for p in range(2) for w in range(4)]
        )
        moves = d["move"][..., :5].reshape(243, 4, 8, 24, 5)
        self.assertTrue(np.all(moves == moves[:, :, :1]))
        self.assertEqual(int(pairs.stable(d).sum()), 236)
        self.assertTrue(np.all(d["custody"] + d["rival"] <= 1))
        self.assertTrue(np.all(d["fore"] + d["back"] <= d["tap"]))

    def test_angles_and_observed_clock(self):
        d = self.d
        q = pairs.clocks(d)
        self.assertEqual(int(pairs.TICKS.sum()), 80)
        self.assertTrue(np.all(q["rate_before"][:, :, 0] == 0))
        np.testing.assert_allclose(q["rate_before"][:, :, 1:], q["rate_after"][:, :, :-1], atol=3.0e-6)
        near = d["obs"][:, :, :, 40] > 0.5
        self.assertTrue(np.all(q["close_before"][~near] == 0))
        at6 = q["close_before"][:, :, 6]
        np.testing.assert_array_equal(at6 == 200, near[:, :, :7].all(-1))
        np.testing.assert_array_equal(
            pairs.streak(np.array([1, 1, 0, 1, 1, 0]), [3, 4, 3, 3, 4, 3]), [3, 7, 0, 3, 7, 0]
        )
        self.assertTrue(np.all((q["tap_ms"] > 0) == d["tap"]))
        self.assertTrue(np.all((q["custody_ms"] > 0) == d["custody"]))

    def test_motion_budget_includes_first_request(self):
        u = self.d["move"][..., 5:]
        self.assertTrue(np.all(u >= [-4, -12, -92.5]))
        self.assertTrue(np.all(u <= [4, 70, 92.5]))
        steps = np.diff(np.concatenate([self.d["arm"][:, :, None], u], axis=2), axis=2)
        self.assertTrue(np.all(abs(steps) <= [1, 11.50001, 17.00001]))
        self.assertTrue(np.all(u[..., 0] == np.rint(u[..., 0])))

    def test_wrist_needs_only_current_input(self):
        d = self.d
        for kind in ("reach", "touch"):
            actor = wrist.Wrist(kind)
            for hand in (-1, 1):
                i = np.flatnonzero(d["obs"][:, 0, 0, 10] == hand)[0]
                j = pairs.NAMES.index(kind) + 20
                old = wrist.start(d["pre"][i], d["arm"][i, j])
                for obs, m in zip(d["obs"][i, j, :4], d["move"][i, j, :4]):
                    x = dict(zip(FIELDS[:41], map(float, obs)))
                    w, old = actor.step(x, m[:5], old)
                    np.testing.assert_allclose(w, m[5:], atol=0.001)
        with self.assertRaises(ValueError):
            wrist.Wrist("unknown")

    def test_split_by_net_side(self):
        expected = [
            [0.659, 0.621, 0.572, 0.677],
            [0.624, 0.464, 0.446, 0.547],
            [0.489, 0.720, 0.550, 0.708],
            [0.295, 0.567, 0.443, 0.602],
        ]
        rows = list(pairs.table(self.d))
        self.assertEqual([n for _, _, n, _ in rows], [117, 119, 117, 119])
        for row, values in zip(rows, expected):
            np.testing.assert_allclose(row[-1]["end"].mean(0), values, atol=0.00051)
