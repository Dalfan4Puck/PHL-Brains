"""Control limits, replay clocks and geometry for Flow. No downloaded files."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from phl_brains import FIELDS, CONTROLS
    from phl_brains.ctu import geometry
    from examples.drive.check import data
    from examples.flow import course, records, turns, wrist, player, games
    from examples import handoff


@unittest.skipIf(np is None, "Needs NumPy")
class FlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = data()["obs"]
        cls.i = int(
            np.flatnonzero(
                (cls.x[:, 40] > 0)
                & (cls.x[:, 9] == 0)
                & (cls.x[:, 18] < 0.2)
                & (cls.x[:, 16] > 0)
                & (cls.x[:, 17] < 3.1)
            )[0]
        )

    def test_motion_ignores_small_crossings_and_is_body_relative(self):
        from progress import form

        b = np.zeros((30, 10, 20))
        p = np.zeros((30, 6))
        b[:, 0, 5] = 1
        b[:, 0, 0] = p[:, 0] = np.arange(30) * 0.2
        b[:, 0, 7] = p[:, 0] + 0.30
        self.assertAlmostEqual(form.blade_motion(p, b, 0)["speed90"], 0)
        b[:6, 0, 7] = p[:6, 0] + [0.3, 0.04, -0.12, 0.09, -0.34, 0.0]
        motion = form.blade_motion(p, b, 0)
        self.assertEqual(motion["swaps"], 2)
        self.assertEqual(motion["reversals"], 3)
        self.assertGreater(motion["speed90"], 6)

    def test_board_and_goal(self):
        p = np.array([[0, 0], [6, 31], [18, 33], [-22, 44], [2, -42], [-18, -41]], "f")
        np.testing.assert_allclose(course.surface(*p.T), geometry.board(p)[0], atol=0.00001)
        self.assertLess(course.space(0.0, 40.9), 0.0)
        self.assertGreater(course.space(0.0, 38.0), 1.0)

    def test_records_have_separate_clocks(self):
        self.assertEqual(turns.END[:4].tolist(), [2, 6, 9, 12])
        self.assertEqual(turns.END[-1], 149)
        m = np.zeros((2, 150, 14), "f")
        m[0, -15:, 8] = 1
        m[1, :, 8] = 1
        m[1, turns.END[:4], 0] = [0.28, 0.03, -0.26, -0.22]
        m[1, [2, 9], 9] = 1
        m[1, 2, 10] = 1
        m[1, 9, 11] = 1
        m[1, 20, 11] = 1
        v = turns.stats(m)
        np.testing.assert_allclose(v[0, :2], [10.0, 100.0])
        np.testing.assert_allclose(v[1, 2:5], [1, 1, 1])
        self.assertEqual(v[0, 5], 0.0)

    def test_decisions(self):
        x = self.x[self.i].copy()
        x[0] = 0.0
        obs = dict(zip(FIELDS, x.tolist(), strict=True))
        bot = player.Flow()
        out = bot.step(obs, handoff.ZERO)
        self.assertIn(player.STEERING, out.fired)
        self.assertTrue(set(CONTROLS).issubset(out.assigned))
        u = np.asarray([[out.controls[k] for k in CONTROLS]], "f")
        self.assertIsNone(records.check_controls(bot, x[None], u))
        u[0, 1] += 1
        self.assertEqual(records.check_controls(bot, x[None], u)[0], 0)
        self.assertEqual(bot.step(obs, handoff.ZERO).memory, out.memory)
        off = bot.step(dict(obs, fallen=1.0))
        self.assertNotIn(player.STEERING, off.fired)
        self.assertNotIn(player.CARRY, off.fired)
        self.assertEqual(off.memory[-15:], wrist.KEEP)

    def test_carry_limits(self):
        for style in ("smooth", "active", "wide"):
            motor = wrist.Wrist(style)
            mem = motor.initial
            z = self.x[self.i]
            h = (z[13], z[14], 8.0, 20.0, -7.0, 0.0, 0.0, 0.0)
            for z in self.x[self.i : self.i + 10]:
                obs = dict(zip(FIELDS, z.tolist(), strict=True))
                out, mem = motor.step(obs, h, z[-8:-3], mem)
                self.assertTrue(np.all(np.abs(out - [h[7], h[3], h[4]]) <= [1.00001, 11.5001, 17.0001]))
                self.assertEqual(out[0], round(out[0]))
                self.assertTrue(np.isfinite(mem).all())
                h = z[13], z[14], 8.0, out[1], out[2], 0.0, 0.0, out[0]

    def test_matched_releases_require_the_same_physics(self):
        self.assertEqual(set(games.REQUESTS), set(records.LABELS))
        self.assertEqual(sum(map(len, games.REQUESTS.values())), 45)
        for style in games.MORE:
            self.assertIn(style + ".zip", records.ROUTE_ASSETS)
        first = {k: np.zeros(2364) for k in ("commands", "b", "ticks", "f", "wrists")}
        other = {k: v.copy() for k, v in first.items()}
        with self.assertRaises(ValueError):
            games.matched(first, other)
        other["commands"][709] = 1
        other["ticks"][2363] = 1
        games.matched(first, other)
        other["wrists"][2362] = 1
        with self.assertRaises(ValueError):
            games.matched(first, other)

    def test_bad_choice(self):
        with self.assertRaises(ValueError):
            wrist.Wrist("guess")
        with self.assertRaises(ValueError):
            records.meet(style="unknown")
