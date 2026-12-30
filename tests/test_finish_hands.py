"""Finish with the hands of Pocket 2 all the way to the net. No game needed."""

import json
import math
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.drive import ROOT as DRIVE, check
    from examples.finish.hands import FADE, FULL, MOST, POCKET, Carrier, PocketHands, mirrored
    from examples.finish.player import Finish
    from examples.release.skater import CARRY, SHOT
    from phl_brains import CONTROLS, FIELDS, compile_brain
    from phl_brains.ctu import cli
    from research.pocket_two import make_pocket_two


@unittest.skipIf(np is None, "Requires NumPy")
class HandsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.films, cls.hands = check.data(), PocketHands()
        cls.coach = cli.entry(DRIVE / "inside.brain.json")

    def film(self, i):
        a, b = self.films["offset"][i:i + 2]
        return [dict(zip(FIELDS, row.tolist(), strict=True)) for row in self.films["obs"][a:b]]

    def arm(self, x):
        return x["attack_right"], x["attack_ahead"], 9., x["base.pitch"], x["base.yaw"], 0., 0., x["base.roll"]

    def test_the_wrist_of_the_file(self):
        """Farther than 22 m from the net the brain file and this wrist ask for the same arm."""
        file, seen = compile_brain(json.dumps(make_pocket_two.build("alone", "inside"))), 0
        self.assertEqual((file.digest, self.hands.digest), (POCKET, POCKET))
        for i in range(0, 317, 9):
            memory = None
            for x in self.film(i):
                x = dict(x, **{"goal.distance": x["goal.distance"] + 20})
                memory = memory or (math.atan2(x["attack_right"], x["attack_ahead"]), 0., FULL, x["base.roll"], x["base.pitch"], 0., x["base.yaw"], 0.)
                r = file.step(x, memory)
                if 3 in r.fired:
                    old = math.sin(memory[0]), math.cos(memory[0]), 9., memory[4], memory[6], 0., 0., memory[3]
                    want, live = self.hands.step(x, old, None, memory[1:3])
                    want = np.clip([math.copysign(math.floor(abs(want[0]) + .5), want[0]), *want[1:]], [-4, -25, -92.5], [4, 80, 92.5])
                    np.testing.assert_allclose(want, [r.controls[k] for k in ("roll", "pitch", "yaw")], atol=1e-9)
                    self.assertAlmostEqual(live[0], r.memory[1])
                    seen += 1
                memory = r.memory
        self.assertGreater(seen, 200)

    def test_both_sides_and_limits(self):
        for i in (0, 40, 235):
            for x in self.film(i):
                old, live = self.arm(x), (.3, 45.)
                (a, one), (b, two) = self.hands.step(x, old, None, live), self.hands.step(*mirrored(x, old), None, live)
                np.testing.assert_allclose(a, b * (-1, 1, -1), atol=1e-9)
                self.assertEqual(one, two)
                self.assertTrue((np.abs(a - [old[7], old[3], old[4]]) <= np.array(MOST) + 1e-9).all())

    def test_first_moment_and_gaps(self):
        x = self.film(3)[0]
        old = self.arm(x)
        first = self.hands.step(x, old, None, (0., 0.))
        np.testing.assert_array_equal(first[0], self.hands.step(x, old, None, (0., FULL))[0])
        live, clocks = first[1], []
        for _ in range(12):                                     # the puck is near, but out of control
            live = self.hands.step(dict(x, close_control=0.), old, None, live)[1]
            clocks.append(live[1])
        self.assertEqual(clocks[:3], [FULL - FADE, FULL - 2 * FADE, FULL - 3 * FADE])
        self.assertEqual(clocks[-1], FADE)                      # it never runs out
        self.assertEqual(self.hands.step(x, old, None, live)[1][1], FULL)
        lost, live = self.hands.step(dict(x, **{"puck.vr": math.nan}), old, None, first[1])
        np.testing.assert_array_equal(lost, [old[7], old[3], old[4]])
        self.assertEqual(live, (0., 0.))

    def test_player(self):
        """Same feet, same moments to shoot and same swings as Finish on recorded sensors. Between them the wrist is Pocket 2's."""
        ours, theirs = Carrier(least=None, drill=True), Finish(self.coach, least=None, drill=True)
        self.assertNotEqual(ours.digest, theirs.digest)
        carries = 0
        for i in (3, 235):
            films = self.film(i)
            a = ours.reset(self.arm(films[0]))
            for x in films:
                b = a[:8] + (0.,) * 18 + a[26:]
                r, q = ours.step(x, a), theirs.step(x, b)
                self.assertEqual([r.controls[k] for k in CONTROLS[:5]], [q.controls[k] for k in CONTROLS[:5]])
                self.assertEqual(SHOT in r.fired, SHOT in q.fired)
                self.assertTrue(np.isfinite([r.controls[k] for k in CONTROLS]).all())
                if CARRY in r.fired:
                    carries += 1
                    want, live = self.hands.step(x, a[26:34], None, a[8:10])
                    self.assertAlmostEqual(r.controls["pitch"], float(np.clip(want[1], -12, 70)))
                    self.assertAlmostEqual(r.controls["yaw"], float(np.clip(want[2], -92.5, 92.5)))
                    self.assertEqual(r.memory[8:10], live)
                else:
                    self.assertEqual(r.memory[8:10], (0., 0.))
                    self.assertEqual([r.controls[k] for k in CONTROLS], [q.controls[k] for k in CONTROLS])
                a = r.memory
        self.assertGreater(carries, 9)

    def test_puck_in_the_air_or_away(self):
        player, x = Carrier(drill=True), self.film(3)[0]
        memory = player.reset(self.arm(x))
        memory = memory[:8] + (.4, 45.) + memory[10:]
        for change in ({"puck.height": .6}, {"stick.gap": 1.6}, {"fallen": 1.}):
            r = player.step(dict(x, **change), memory)
            self.assertNotIn(CARRY, r.fired)
            self.assertEqual(r.memory[8:10], (0., 0.))          # when he wins it back he starts as on the first decision
        behind = dict(x, **{"goal.right": -x["goal.right"], "goal.ahead": -2., "goal.distance": 2.5})
        self.assertTrue(np.isfinite([player.step(behind, memory).controls[k] for k in CONTROLS]).all())


if __name__ == "__main__":
    unittest.main()
