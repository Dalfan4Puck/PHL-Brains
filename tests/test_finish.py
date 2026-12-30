"""The shooter that sees the goalie: flight, goalie, chance and trigger. No game needed."""

from pathlib import Path
import contextlib
import io
import re
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.drive import ROOT as DRIVE, check
    from examples.drive.choose import offer
    from examples.drive.player import Drive
    from examples.finish import SWINGS, chance, goalie, player, weights
    from examples.release.skater import SHOT
    from phl_brains import CONTROLS, FIELDS
    from phl_brains.ctu import cli


@unittest.skipIf(np is None, "Requires NumPy")
class FinishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = weights()
        cls.films = check.data()
        cls.coach = cli.entry(DRIVE / "none.brain.json")
        cls.drive = Drive(cls.coach, drill=True)

    def seen(self, i, keeper=None):
        """A recorded view of an empty rink. keeper puts a goalie into it: metres to the right of the net's centre, and out of it."""
        x = dict(zip(FIELDS, self.films["obs"][i].tolist(), strict=True))
        if keeper:
            side, out = keeper
            right, ahead = x["attack_right"], x["attack_ahead"]
            x["goalie.right"] = x["goal.right"] + side * ahead - out * right
            x["goalie.ahead"] = x["goal.ahead"] - side * right - out * ahead
            x["goalie.distance"] = float(np.hypot(x["goalie.right"], x["goalie.ahead"]))
            x["goalie.vr"] = x["goalie.vf"] = 0.
        return x

    def known(self, count=6):
        at = self.films["offset"][:-1][:count] + np.maximum(self.films["start"][:count], 0)
        obs = self.films["obs"][at].astype(float)
        arms = np.stack([offer(o)[::80] for o in obs]).astype("f")
        return obs, chance.layers(self.drive, obs, arms, np.zeros(len(obs), "f"))

    def moment(self, i, keeper=(0., 1.4, 0., 0.)):
        """Drive's moment in recorded approach i with a goalie in the net: to the right, out, and both speeds. And the last arm."""
        x = self.seen(int(self.films["offset"][i] + self.films["start"][i]), keeper[:2])
        r, a = x["attack_right"], x["attack_ahead"]
        x["goalie.vr"], x["goalie.vf"] = keeper[2] * a - keeper[3] * r, -keeper[2] * r - keeper[3] * a
        return x, (r, a, 9., x["base.pitch"], x["base.yaw"], 0., 0., x["base.roll"])

    def test_known_answers(self):
        """Six recorded moments, each with a goalie who moves. The hope and the chosen swing stay what they are."""
        for i, keeper, hope, size in ((3, (.3, 1.4, -2., 1.), .400, 807.), (31, (-.4, 1.8, 2., 0.), .276, 1194.8), (128, (.8, 1.2, 1.5, -1.), .169, 583.9),
                                      (183, (-.9, 1.5, -1., 1.), .110, 1024.2), (206, (0., 2., -2.5, .5), .233, 1031.8), (255, (.5, 1., 2., 1.), .235, 835.)):
            swing, says = chance.best(self.w, self.drive, *self.moment(i, keeper))
            np.testing.assert_allclose((says, np.abs(swing).sum() / 1e3), (hope, size / 1e3), atol=.003)

    def test_when_he_shoots(self):
        """Just above 25%, or just above 10% when it is urgent. Never without the puck, after a fall, or from too far or too near."""
        x, old = self.moment(3)
        calm = dict(x, threat=9., time=20., remaining=20., **{"goal.distance": 9.})
        self.assertTrue(player.may(calm))
        for change in (dict(close_control=0.), dict(fallen=1.), {"goal.distance": 17.}, {"goal.distance": 1.}):
            self.assertFalse(player.may(dict(calm, **change)), change)
        he, swing = player.Finish(self.coach, drill=True), np.arange(39.).reshape(13, 3)
        for change, enough in (({}, .25), (dict(threat=1.4), .1), ({"goal.distance": 4.4}, .1), (dict(remaining=.9), .1)):
            for hope, what in ((enough - .01, player.AGAIN), (enough + .01, player.START)):
                with mock.patch.object(player, "best", return_value=(swing, hope)):
                    self.assertEqual(he.wants(dict(calm, **change), old)[0], what, change)
        with mock.patch.object(player, "best", return_value=(swing, 1.)):
            self.assertEqual(he.step(calm).memory[34:], tuple(swing.ravel()))

    def test_puck_in_the_air(self):
        t, high = goalie.fly(np.array([10., 10, 10]), np.array([25., 35, 45]), 3., .1)
        self.assertTrue((np.diff(t) < 0).all())
        self.assertLess(t[1] - t[2], .05)                       # far harder, hardly sooner
        self.assertTrue((high >= goalie.ICE).all())
        self.assertAlmostEqual(float(goalie.fly(0., 30., 2., .4)[1]), .4, places=2)

    def test_goalie(self):
        rule = self.w["rule"]
        gap = np.linspace(0, 3, 40)
        self.assertTrue((np.diff(goalie.beaten(gap, .2, 0., .1, rule)) >= 0).all())
        self.assertGreater(goalie.beaten(.8, .1, 0., 1.4, rule), goalie.beaten(.8, .1, 0., .2, rule))        # over his shoulder
        self.assertGreater(goalie.beaten(1., .2, -3., .2, rule), goalie.beaten(1., .2, 3., .2, rule))         # against his movement
        start = np.array([.3, 1.8, 2., -1.])
        np.testing.assert_allclose(np.array(goalie.later(start, (2., 8.), 0., self.w))[:2], start[:2])
        gap, t, drift, high = goalie.beside((1., 2., 1., 0.), (0., 12.), 0., 20., 0., .1)
        self.assertAlmostEqual(float(gap), 1.)
        self.assertLess(float(drift), 0)                        # he skates away from this shot

    def test_chance(self):
        self.assertEqual(len(self.w["shot"]), SWINGS)
        obs, known = self.known()
        empty, same = chance.chance(self.w, obs, known)
        np.testing.assert_array_equal(empty, same)
        there = np.repeat([[0., 1.4, 0, 0]], len(obs), 0)
        _, full = chance.chance(self.w, obs, known, there)
        self.assertTrue((full <= empty + 1e-9).all() and (full >= 0).all())
        _, gone = chance.chance(self.w, obs, known, np.repeat([[30., 1.4, 0, 0]], len(obs), 0))
        self.assertGreater(gone.sum(), 2 * full.sum())
        _, few = chance.chance(self.w, obs, known, there, allowed=lambda i: slice(0, 4000))
        self.assertFalse(np.array_equal(few, full))

    def test_goalie_seen(self):
        for k in (0, 40, 400):
            x = self.seen(k, (.6, 1.8))
            o = np.array([[x[n] for n in FIELDS]])
            np.testing.assert_allclose(chance.sees(o)[0], [.6, 1.8, 0, 0], atol=1e-6)

    def run_film(self, actor, i, keeper=None):
        """Which decisions of a recorded approach start or carry a shot."""
        a, b = self.films["offset"][i:i + 2]
        memory, out = None, []
        for k in range(a, b):
            x = self.seen(k, keeper)
            if memory is None:
                r = actor.step(x)
            else:
                r = actor.step(x, memory)
            memory = r.memory
            self.assertEqual(len(memory), 73)
            self.assertTrue(np.isfinite([r.controls[c] for c in CONTROLS]).all())
            out.append(SHOT in r.fired)
        return out

    def test_trigger(self):
        always, never = (player.Finish(self.coach, least=v, drill=True) for v in (0., 1.01))
        self.assertTrue(any(self.run_film(always, 3)))
        self.assertFalse(any(self.run_film(never, 3)))
        same = player.Finish(self.coach, least=None, drill=True)
        for i in (0, 3, 4, 8, 235):
            self.assertEqual(self.run_film(same, i, (0., 1.4)), self.run_film(self.drive, i, (0., 1.4)))
        self.assertEqual(len({p.digest for p in (always, never, same, self.drive)}), 4)

    def test_waits_for_a_chance(self):
        x = self.seen(int(self.films["offset"][3] + max(self.films["start"][3], 0)), (0., 1.4))
        old = (x["attack_right"], x["attack_ahead"], 9., x["base.pitch"], x["base.yaw"], 0., 0., x["base.roll"])
        swing, hope = chance.best(self.w, self.drive, x, old)
        self.assertEqual(swing.shape, (13, 3))
        self.assertTrue(0 <= hope <= 1)
        self.assertEqual(player.Finish(self.coach, least=hope * .99, drill=True).wants(x, old)[0], player.START)
        far = dict(x, threat=9., time=.2, remaining=20.)
        self.assertTrue(player.hurry(dict(far, time=20., remaining=.2)))
        if not player.hurry(far):
            self.assertEqual(player.Finish(self.coach, least=hope * 1.01 + 1e-6, drill=True).wants(far, old)[0], player.AGAIN)
        self.assertEqual(player.Finish(self.coach, least=0., drill=True).wants(dict(x, fallen=1.), old)[0], player.AGAIN)

    def test_example_on_the_page(self):
        """The Python lines of the page run as they stand, with NumPy only."""
        page = Path(player.__file__).with_name("README.md").read_text(encoding="utf-8")
        lines, = re.findall(r"```python\n(.*?)```", page, re.S)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(lines, {})
        self.assertRegex(out.getvalue(), r"^\(13, 3\) \d+%\n$")


if __name__ == "__main__":
    unittest.main()
