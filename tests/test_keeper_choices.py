"""First shot events, native goal timing and the paired goalie drill."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from research.flight import keeper, goalie, web_keeper


@unittest.skipIf(np is None, "Requires NumPy")
class KeeperTests(unittest.TestCase):
    def example(self):
        n = 2
        z = {k: np.zeros(shape, dtype=typ) for k, (typ, shape) in keeper.signature(n, n * 16 * 8).items()}
        z["index"][:] = [60, 20]
        z["row"][:] = [101, 40]
        z["offset"][:] = np.arange(33) * 8
        z["stable"][:] = 1
        z["shot"][:, :, [1, 11]] = -1
        z["initial"][:, 6] = 39.0
        z["near"][:] = 1
        for i, (event, goal) in enumerate([(1, 4), (6, 5), (6, -1), (2, 5), (0, 6), (6, 7), (2, -1)]):
            if event:
                z["shot"][0, i] = [1, 1, 7.0, 35.0, 1, 1, 0, event, 1, 0.8, 0.3, 4]
                z["attempts"][0, i] = 1
            if goal >= 0:
                z["data"][i * 8 + goal, 16] = 1.0
                z["goal"][0, i] = 1
        return z

    def test_first_shot_requires_trigger(self):
        d = keeper.validate(self.example())
        f = keeper.measures(d)
        self.assertEqual(keeper.triggers(d)[0, :7].tolist(), [4, 5, -1, 5, 6, 7, -1])
        self.assertEqual(np.flatnonzero(f["direct"]).tolist(), [0, 1])
        self.assertEqual(np.flatnonzero(f["other"]).tolist(), [3, 4, 5])
        self.assertEqual(np.flatnonzero(f["save"]).tolist(), [6])
        self.assertEqual(int(f["hard"].sum()), 2)
        np.testing.assert_array_equal(f["goals"], f["direct"] | f["other"])

    def test_never_count_native_flags_twice(self):
        d = self.example()
        d["data"][5, 16] = 1
        self.assertEqual(int(keeper.measures(keeper.validate(d))["goals"].sum()), 5)

    def test_trace_indices(self):
        d = self.example()
        self.assertEqual(keeper.clip(d, 0, 1)[5, 16], 1)
        for j, k in ((0, 16), (2, 0), (-1, 0), (0, -1)):
            with self.assertRaises(ValueError):
                keeper.clip(d, j, k)
        for key, idx, val in [
            ("offset", 3, 16),
            ("goal", (0, 1), 0),
            ("data", (0, 16), 2),
            ("index", 0, -1),
            ("shot", (0, 0, 11), 8),
            ("shot", (0, 0, 1), 0.5),
            ("attempts", (0, 0), -1),
            ("shot", (0, 0, 7), 12),
            ("stable", (0, 0), 0),
            ("near", 0, 0),
        ]:
            d = self.example()
            d[key][idx] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                keeper.validate(d)

    def test_reject_the_full_start_if_any_choice_drifts(self):
        d = self.example()
        d["stable"][1, 0] = 0
        d["drift"][1, 0, 0] = 0.04
        self.assertEqual(keeper.common(keeper.validate(d)).tolist(), [True, False])
        d["intervened"][0, 7] = 1
        self.assertFalse(keeper.common(d).any())

    def test_read_only_from_delayed_pose(self):
        d = self.example()
        m = dict(
            row=np.zeros(61, int), obs=np.zeros((61, 160)), arms=np.zeros((61, 16, 13, 3)), spin=np.zeros(61)
        )
        m["row"][d["index"]] = d["row"]
        m["obs"][:, 14] = 1
        d["delayed"][:, :, 4] = -2.0
        d["delayed"][:, :, 6] = 4.0
        d["keeper"][:, :, 4] = 7.0
        o, _, _ = keeper.inputs(d, m)
        self.assertEqual(o[0, 128], -2.0)
        self.assertEqual(o[0, 129], 4.0)
        self.assertEqual(m["obs"][60, 128], 0)
        d["row"][1] = 0
        with self.assertRaises(ValueError):
            keeper.inputs(d, m)

    def test_two_players_and_no_spectators(self):
        h = dict(b=np.zeros((1, 34, 2, 48), "f"), f=np.zeros((1, 34, 12), "f"))
        h["b"][0, :, :, 0] = [1, -1]
        sc = goalie.opening(h, 0)
        self.assertEqual(sc.roles.tolist(), [1] + [0] * 8 + [3])
        self.assertEqual(sc.b[-1, :, 0].tolist(), [1] + [0] * 8 + [-1])

    def test_positions_survive_web_roundtrip(self):
        q = keeper.clip(self.example(), 0, 0)
        q[:, 0] = np.linspace(-1.47, 2.87, len(q))
        q[:, 20] = 40.1
        q[1, 7] = 0.3
        q[3, 41] = 1
        code = np.asarray(web_keeper.frames(q)).reshape(-1, 12)
        p = code[:, :-1].cumsum(0) / 100
        np.testing.assert_allclose(q[:, 0], p[:, 0], atol=0.0051)
        np.testing.assert_allclose(q[:, 20], p[:, 5], atol=0.0051)
        self.assertEqual(code[:, -1].tolist(), [0, 1, 0, 2, 0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
