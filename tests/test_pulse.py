"""Independent checks for the transfer and post-transfer shot models."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples import pulse, handoff
    from examples.pulse import approach, chances, check, player, transfer
    from phl_brains.ctu import cli
    from phl_brains.sensors import FIELDS


@unittest.skipIf(np is None, "Requires NumPy")
class PulseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.swings = pulse.swings()
        cls.handles = pulse.handles()
        cls.body = cli.entry(str(pulse.ROOT.parent / "cradle.brain.json"))
        cls.skater = player.Pulse(cls.body)

    def test_splits(self):
        d = self.swings
        self.assertEqual(set(self.handles["game"]), set(range(59, 90)))
        self.assertEqual(int(sum(self.handles["game"] < 85)), 1972)
        np.testing.assert_array_equal(d["game"], self.handles["game"][d["group"][:, 0]])
        self.assertEqual(int(sum(d["game"] >= 85)), 1417)
        stable = (d["drift"][:, 0] < 0.02) & (d["drift"][:, 1] < 0.45)
        self.assertEqual(int(sum(stable & (d["game"] < 85))), 6610)
        self.assertTrue(np.all((d["choice"] >= 0) & (d["choice"] < 768)))
        for data in (d, self.handles):
            self.assertEqual(set(np.unique(data["obs"][:, 44:152])), {0.0, 120.0})
        self.assertTrue(np.all((self.handles["outcomes"] >= 0) & (self.handles["outcomes"] <= 1)))
        bounded = np.concatenate((d["obs"][:, None, 157:], d["arms"]), axis=1)
        self.assertTrue(np.all(abs(np.diff(bounded, axis=1)) <= np.array([1, 14, 27]) + 0.0001))

    def test_carry(self):
        prior, selected = check.handling(self.skater.tools.nets, 1)
        self.assertEqual(prior.shape, (428, 22))
        self.assertGreater(selected[:, 0].mean(), prior[:, 0].mean())
        self.assertGreater(selected[:, 4].mean(), prior[:, 4].mean())
        self.assertLess(selected[:, 6].mean(), prior[:, 6].mean())

    def test_report(self):
        y, old, new = check.calibration(self.skater.nets)
        np.testing.assert_array_equal(y.sum(0), [423, 169, 203])
        self.assertLess(abs(new[:, 0].mean() - y[:, 0].mean()), 0.025)
        self.assertTrue(np.all(((new - y) ** 2).mean(0) < ((old - y) ** 2).mean(0)))
        src, z = check.choices(self.skater.nets)
        self.assertEqual(int((src == 1).sum()), 242)
        self.assertEqual(int((src == 2).sum()), 245)
        self.assertGreater(int(sum((z[:, 2] > 0) & (z[:, 5] >= 32))), 135)

    def test_motion(self):
        # The clock, memory, controls and inferred release depend on the current state only.
        d = self.swings
        handoff_count = release_count = 0
        for a in range(0, 300, 5):
            x = dict(zip(FIELDS, map(float, d["obs"][a])))
            previous = (
                x["attack_right"],
                x["attack_ahead"],
                9.0,
                x["base.pitch"],
                x["base.yaw"],
                0.0,
                0.0,
                x["base.roll"],
            )
            old = self.skater.reset(previous)
            action = self.skater.step(x, old)
            self.assertEqual(action, self.skater.step(x, old))
            self.assertEqual(len(action.memory), 73)
            handoff_count += int(player.CARRY in action.fired)
            release_count += int(player.SHOT in action.fired)
            for k, v in zip(player.AXES, player.STEP):
                self.assertLessEqual(abs(action.controls[k] - x["base." + k]), v + 0.0001)
            self.assertFalse(player.window(dict(x, fallen=1), self.skater.style))
            self.assertFalse(player.window(dict(x, close_control=0), self.skater.style))
        self.assertGreater(release_count, 0)
        self.assertGreater(handoff_count, 0)
        self.assertEqual(len(transfer.choices()), 7)

    def test_approach(self):
        d = approach.data()
        self.assertEqual(set(d["game"]), set(range(85, 90)))
        self.assertEqual(int(np.sum(d["frontal"])), 164)
        n = d["length"]
        self.assertTrue(np.all((n >= 3) & (n <= 26)))
        np.testing.assert_allclose(
            d["bot"][:, :, 0], np.repeat(d["human"][:, None, 0], 2, axis=1), rtol=0, atol=0.03
        )
        for j, counts in enumerate([(62, 31, 48, 24, 38), (108, 37, 75, 25, 60)]):
            s = approach.summary(d["results"][:, j], d["details"][:, j])
            self.assertEqual(
                tuple(s[k] for k in ("on", "placed", "hard", "hard_placed", "quick_hard")), counts
            )
        comparison = approach.motion(d, d["frontal"] > 0)
        self.assertLess(abs(comparison[2, 0] - comparison[0, 0]), 0.4)
        self.assertLess(comparison[2, 2], comparison[0, 2])
        alt = approach.motion(d, d["frontal"] == 0)
        self.assertGreater(alt[2, 1], 2 * alt[0, 1])

    def test_visibility_windows(self):
        raw = [1, 2, 5, 7, 8, 13]
        # The visible subset can split a raw window. Count raw windows with any view separately.
        self.assertEqual(
            chances.summary(raw, [1, 7, 8]),
            dict(raw_frames=6, visible_frames=3, raw_visits=2, visits_with_view=1, visible_visits=2),
        )
        self.assertEqual(chances.summary([], [])["raw_visits"], 0)
        for bad in ([1, 1], [1, 0], [3]):
            with self.assertRaises(ValueError):
                chances.summary(raw, bad)

    def test_contact_time(self):
        r = np.zeros((5, 10))
        r[:, 2] = 1
        r[:, 5] = [32, 32, 32, 32, 31]
        r[:, 7] = [28, 29, 10, 14, 25]
        starts = np.array([[3], [3], [3], [-1], [3]])
        self.assertEqual(approach.summary(r, starts)["quick_hard"], 1)

    def test_angle(self):
        x = {
            "goal.right": 0.0,
            "goal.ahead": 10.0,
            "attack_right": 0.0,
            "attack_ahead": 1.0,
            "puck.right": 0.0,
            "puck.ahead": 1.0,
            "puck.vr": 0.0,
            "puck.vf": 4.0,
        }
        self.assertGreater(player.aperture(x), player.aperture(x, 0.0))
        self.assertLess(player.aperture(dict(x, **{"puck.right": 16.0})), player.aperture(x))
        self.assertLess(player.aperture(dict(x, **{"goal.ahead": 0.8})), 0)
        self.assertAlmostEqual(
            player.aperture(dict(x, **{"puck.right": 16.0})),
            player.aperture(dict(x, **{"puck.right": -16.0})),
        )
        self.assertEqual(len(handoff.ZERO), 8)


if __name__ == "__main__":
    unittest.main()
