"""Keep the batched research skater on the public clock and field of view."""

import unittest
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None
else:
    from research import teamplay as team
    from research.teamplay import replay
    from research.teamplay.play import totals
    from phl_brains import FIELDS
    from phl_brains.ctu import openings, skater


@unittest.skipIf(np is None, "Install NumPy")
class TeamTest(unittest.TestCase):
    def setUp(self):
        self.play = openings.schedule(["D01"])[0]
        self.f = self.play.f[-1].copy()
        self.b = self.play.b[-1].copy()
        self.frame = SimpleNamespace(b=self.b, f=self.f)
        self.u = np.zeros((10, 12), "f")
        self.u[:, 6] = np.arange(10)
        self.w = {i: np.full((3, 3), i, "f") for i in range(10)}

    def test_shape_all_formats(self):
        self.assertEqual(replay.smoke(replay.Probe), 66)
        self.assertEqual(team.FEATURES, FIELDS[:-8])
        self.assertTrue(all(not k.startswith("base.") for k in team.FEATURES))
        red, blue = replay.fixture("4v1-g")
        # The native imbalance adapter selects by proximity, retaining role
        # order after assigning the first skater to the forward slot.
        self.assertEqual(red[1].tolist(), openings.schedule(["D01"], "4v1-g")[0].roles[:4].tolist())
        self.assertEqual(int((red[1] != 0).sum()), 4)
        self.assertEqual(blue[1].tolist(), [1, 0, 0, 0])
        self.assertFalse(blue[0][1:].any())
        self.assertEqual(blue[0][0, team.FEATURES.index("mate1.distance")], 120)
        self.assertLess(blue[0][0, team.FEATURES.index("rival4.distance")], 120)

    def test_same_sensor_and_defenders(self):
        previous = self.play.b[-4]
        for side in (0, 1):
            slot = side * 5
            x, roles = team.observe(self.b, previous, self.f[4:10], self.play.roles, side, 0, 900)
            row = skater.view(self.b, previous, self.f[4:10], self.play.roles, slot, self.u[slot], 0, 900)
            np.testing.assert_array_equal(x[0], np.asarray([row[k] for k in team.FEATURES], "f"))
            np.testing.assert_array_equal(roles, [1, 1, 2, 2])
            self.assertEqual(sum(x[2, team.FEATURES.index(f"mate{j}.forward")] for j in (1, 2, 3)), 2)
            self.assertEqual(sum(x[0, team.FEATURES.index(f"mate{j}.forward")] for j in (1, 2, 3)), 1)
            for i in range(4):
                dr = np.linalg.norm(previous[9 - slot, [4, 6]] - self.b[slot + i, [4, 6]])
                self.assertAlmostEqual(x[i, team.FEATURES.index("goalie.distance")], dr, places=4)
                self.assertAlmostEqual(x[i, 11], (1 - 2 * side) * self.b[slot + i, 4], places=5)

    def test_lag_and_exchange(self):
        shift = team.Shift(self.play, 4, red=replay.Probe(), blue=replay.Probe())
        old_u = self.u.copy()
        calls = []
        for k in range(4):
            self.f[0] = k
            self.b[5, 4] += 1
            out, paths = shift.step(self.frame, self.u, self.w, lambda *a: calls.append(a))
        self.assertEqual([x[1] for x in calls], [0, 1] * 4)
        self.assertEqual(set(paths), {4, 9})
        np.testing.assert_array_equal(out[[4, 9]], self.u[[4, 9]])
        np.testing.assert_array_equal(self.u, old_u)
        for i in (4, 9):
            np.testing.assert_array_equal(paths[i], self.w[i])
        np.testing.assert_array_equal(out[shift.mask, 6], np.full(8, 30))
        self.assertEqual(shift.lag[0][5, 4], self.play.b[-1, 5, 4] + 2)
        frame0 = self.play.b[-1].copy()
        frame0[5, 4] += 1
        x, _ = team.observe(self.b, frame0, self.f[4:10], self.play.roles, 0, 3, 4)
        np.testing.assert_array_equal(calls[-2][2], x)
        with self.assertRaises(ValueError):
            shift.step(self.frame, self.u, self.w)

    def test_replay_has_no_future_or_action_leak(self):
        b = np.tile(self.b, (6, 1, 1))
        f = np.tile(self.f, (6, 1))
        f[:, 0] = np.arange(6)
        tape = dict(f=f, b=b, commands=np.tile(self.u, (5, 1, 1)))
        x, y = replay.baseline(self.play, 900, tape, 1)
        self.assertEqual(y.shape, (5, 4, 8))
        tape["commands"][:] = 8
        tape["b"][2:, 5, 4] += 2
        tape["f"][3:, 4] += 1
        z, _ = replay.baseline(self.play, 900, tape, 1)
        np.testing.assert_array_equal(z[:2], x[:2])
        self.assertNotEqual(x[2, 0, 11], z[2, 0, 11])
        self.assertEqual(x[0, 0, 1], 30)

    def test_never_trust_mutable_arguments(self):
        class Writer:
            def reset(self):
                self.ready = True

            def step(self, x, r):
                x[:] = 99
                r[:] = 0
                return np.zeros((4, 8))

        a = Writer()
        with self.assertRaises(ValueError):
            team.Shift(self.play, 3, a, a)
        shift = team.Shift(self.play, 3, blue=a, entry_only=True)
        seen = []
        out, paths = shift.step(self.frame, self.u, self.w, lambda *a: seen.append(a))
        self.assertTrue(a.ready)
        self.assertEqual(set(paths), set(range(10)) - {5})
        self.assertEqual(seen[0][3].tolist(), [1, 1, 2, 2])
        self.assertEqual(seen[0][2][0, 0], 0.0)
        self.assertFalse(out[5].any())
        np.testing.assert_array_equal(out[~shift.mask], self.u[~shift.mask])
        self.assertEqual(len(self.w), 10)
        with self.assertRaises(ValueError):
            shift.step(self.frame, self.u, self.w)

    def test_decoder_and_rejections(self):
        r = [1, 1, 2, 0]
        a = np.zeros((4, 8))
        a[0] = [-0.5, 4, 0.5, 0.4, 0.9, -4.4, -100, 200]
        with self.assertRaises(ValueError):
            team.checked(a, r)
        out = team.decode(a, r)
        self.assertEqual(out[0].tolist(), [-1, 1, 1, 0, 1, -4, -25, 92.5])
        np.testing.assert_array_equal(team.checked(out, r), out)
        for bad in [out[:3], out[:, :7], out + np.nan, out + 1, np.zeros((4, 8), dtype=object)]:
            with self.assertRaises(ValueError):
                team.checked(bad, r)
        out[3, 5] = 1
        with self.assertRaises(ValueError):
            team.checked(out, r)
        out[3, 5] = 0
        out[1, 1] = 0.1
        with self.assertRaises(ValueError):
            team.checked(out, r)

    def test_team_goals_and_slots(self):
        d = dict(roles=self.play.roles.tolist(), goal=-1, metrics=[{}] * 10)
        row = {k: 1 for k in totals(dict(d, roles=[0] * 10), 0)}
        d["metrics"] = [row] * 10
        for j in (0, 1):
            z = totals(d, j)
            self.assertEqual(z["gf"], j)
            self.assertEqual(z["ga"], 1 - j)
            self.assertEqual(z["shots"], 4)
