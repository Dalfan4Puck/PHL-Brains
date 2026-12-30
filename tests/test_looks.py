"""A look at the net: the same window as Codex's shooter, and a page that tells the results."""
from importlib.util import find_spec
from pathlib import Path
import json
import unittest

STUDY = Path(__file__).resolve().parents[1] / "research" / "looks"
LONG = .6


def cell(v):
    return "{:.0f}% [{:.0f}, {:.0f}]".format(*(100 * x for x in v))


class LooksPageTest(unittest.TestCase):
    def setUp(self):
        self.page = (STUDY / "README.md").read_text(encoding="utf-8").replace("**", "")
        self.found = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))

    def test_the_two_columns(self):
        bot, people = self.found["Drive"], self.found["people"]
        first = people["to the first good moment"]
        for words, key in (("Ready at some time in the look", "ready at some time"), ("Puck in its place at some time in the look", "puck in its place at some time"),
                           ("Ready, if the puck was in its place", "ready, if the puck was in its place"), ("Swing, or hard shot, in the look", "shot or swing")):
            self.assertIn(f"| {words} | {cell(bot[key])} | {cell(people[key])} |", self.page)
        names = {"Everything in order": "all in order", "Puck too far from him, or too near to him": "puck too far or too near",
                 "Too far, more than 2.52 m from the shoulder": "puck too far from him", "Too near, less than 1.16 m": "puck too near to him",
                 "Angle too small": "angle too small", "Angle too big": "angle too big",
                 "Blade not behind the puck": "blade not behind the puck", "Blade too far from the puck": "blade too far from the puck"}
        for words, key in names.items():
            self.assertIn(f"| {words} | {cell(bot[key])} | {cell(people[key])} | {cell(first[key])} |", self.page)
        self.assertEqual([round(bot["looks"] * bot[k][0]) for k in ("puck in its place at some time", "ready at some time")], [12, 6])
        self.assertIn("into a place to shoot from in 12 of 21 looks, again as often as theirs. But then he was ready in only 6 of the 12, and people in "
                      f"{100 * people['ready, if the puck was in its place'][0]:.0f}%", self.page)
        change = bot["ready if this were always right"]
        self.assertEqual(change["nothing"], 6)
        self.assertIn("With a blade that is always right he would have been ready in {blade} of the 21 looks, with the right angle in {angle}, "
                      "with the right distance in {distance}".format(**change), self.page)
        key = "per 10 seconds with the puck"
        self.assertIn(f"| Looks per 10 seconds with the puck | {bot[key]} | {people[key]} |", self.page)
        rate = [r["looks"] * r["shot or swing"][0] / r["metres to the puck"]["seconds"] * 10 for r in (bot, self.found["people, to the shot"])]
        self.assertIn("{:.2f} swings per 10 seconds. People take {:.2f} hard shots from such looks".format(*rate), self.page)
        for name, r in (("Drive", bot), ("People", people)):
            r = r["straight at the net for 0.4 s"]
            share = f" ({100 * r['ready'] / r['looks']:.0f}%)" if name == "People" else ""
            self.assertIn(f"| {name} | {r['looks']:,} | {r['ready']}{share} |", self.page)
        r = first["straight at the net for 0.4 s"]
        self.assertIn(f"then people were ready in {r['ready']} of {r['looks']}, {100 * r['ready'] / r['looks']:.0f}%", self.page)
        r = people["straight at the net for 0.4 s"]
        self.assertIn(f"In {r['later']} of them people were not ready at first and got there. It took them {r['seconds']:.1f} seconds. They turned by "
                      f"{r['degrees turned']:.0f} degrees and moved the puck by {r['metres moved']:.1f} metres", self.page)

    def test_the_longest_looks(self):
        def number(v, digits):
            return f"{v:.{digits}f}".replace("-", "−")
        looks = self.found["Drive"]["each look"]
        self.assertEqual((len(looks), sum(e["ready"] > 0 for e in looks), sum(e["swing"] for e in looks)), (21, 6, 5))
        self.assertEqual(sum(e["seconds"] >= LONG for e in looks), 10)
        for e in looks:
            if e["seconds"] >= LONG:
                wrong = ", ".join(k for k, v in e["faults"].items() if v >= .5)
                puck, spot = (", ".join(number(v, 1) for v in e[k][:2]) for k in ("puck", "spot"))
                spot = spot if e["spot"][2] else "there already"
                self.assertIn("&time={:.2f}) | {:.1f} s | {:.0f} to {:.0f} m | {}° | {} | {} | {}".format(
                    e["time"] - .5, e["seconds"], *e["metres"], number(e["net"], 0), puck, spot, wrong), self.page)

    def test_the_swings(self):
        def metres(v):
            return f"{v:+.1f} m".replace("-", "−")
        found = json.loads((STUDY / "swings.json").read_text(encoding="utf-8"))
        words = {"keeper": "Keeper", "goal": "Goal", None: "Wide"}
        for name, label in ("drive", "Drive"), ("setup", "2D hands"):
            for r in found[name]:
                start = f"| {label}, {r['shift']}, {r['time']:.1f} s | {r['metres']:.0f} m | "
                if r["leaves"] is None:
                    self.assertIn(start + f"{r['meets'] / 100:.2f} to never | | | Blocked.", self.page)
                    continue
                place = r["metres_from_the_middle"]
                self.assertIn(start + f"{r['strongest'] / 100:.2f} to {r['leaves'] / 100:.2f} s | {metres(place['early'])} | {metres(place['left'])} | "
                              f"{words[r['result']]} |", self.page)
                gone, moved = r["leaves"] - r["strongest"], place["early"] - place["left"]
                self.assertTrue(4 < moved < 13.5 if gone > 5 else abs(moved) < 1, r)
        shots = [r["metres_from_the_middle"] for r in found["setup"] if r["leaves"]]
        self.assertEqual([sum(abs(m[k]) < 1.7191 for m in shots) for k in ("early", "left")], [5, 2])
        self.assertIn("{sure_on_target} of the {sure} drill swings".format(**found["drill"]), self.page)

    def test_metres_to_the_puck(self):
        shifts = self.found["metres to the puck in the 1v1 shifts"]
        rows = {"People": self.found["people"]["metres to the puck"], "Drive": self.found["Drive"]["metres to the puck"],
                "Touch, Cradle's feet": shifts["none-touch"], "Touch, `short` feet": shifts["short-touch"],
                "Touch, `inside` feet": shifts["inside-touch"], "Gather, old hands": shifts["Gather, old hands"]}
        for name, r in rows.items():
            low, middle, high = r["quarters"]
            self.assertIn(f"| {name} | {r['seconds']:,.0f} s | {middle:.2f} m | {low:.2f} to {high:.2f} m | {100 * r['too_far']:.0f}% |", self.page)


@unittest.skipUnless(find_spec("numpy"), "NumPy required")
class LooksTest(unittest.TestCase):
    def row(self, **more):
        """He skates at the net 15 metres away with the puck beside him and the blade behind it."""
        from phl_brains import FIELDS
        import numpy as np
        x = dict.fromkeys(FIELDS[:41], 0.)
        x.update({"hand": 1, "attack_ahead": 1, "puck.right": 1.3, "puck.ahead": 1.5, "stick.right": 1.5, "stick.ahead": 1.3, "stick.gap": .3,
                  "puck.height": .05, "goal.right": -.5, "goal.ahead": 15, "goal.distance": 15, "close_control": 1})
        x.update(more)
        return x, np.array([x[k] for k in FIELDS[:41]])

    def test_the_window_is_the_shooters(self):
        """Ten thousand random poses, and both say the same."""
        import numpy as np
        from phl_brains import FIELDS
        from examples.pulse.player import PLANS, aperture, window as theirs
        from research.looks.run import in_view, window
        rng, rows, said, seen = np.random.default_rng(3), [], [], []
        style = next(p for p in PLANS.values() if p.extent == 1)
        for _ in range(10_000):
            side, ahead, net = rng.uniform(-2, 2), rng.uniform(.2, 2.6), rng.uniform(-1, 1)
            far, hand = rng.uniform(3, 25), rng.choice([-1, 1])
            x, row = self.row(**{"hand": hand, "puck.right": side, "puck.ahead": ahead, "stick.right": side + rng.normal(0, .4),
                                 "stick.ahead": ahead + rng.normal(0, .3), "stick.gap": rng.uniform(.2, .8), "goal.distance": far,
                                 "goal.right": far * np.sin(net), "goal.ahead": far * np.cos(net), "attack_right": .3, "attack_ahead": .95,
                                 "puck.vr": rng.normal(), "puck.vf": rng.normal(6), "puck.height": rng.uniform(0, .3)})
            rows.append(row), said.append(bool(theirs(x, style))), seen.append(aperture(x))
        self.assertEqual(len(FIELDS[:41]), len(rows[0]))
        self.assertGreater(sum(said), 200)
        self.assertEqual(window(np.array(rows)).tolist(), said)
        np.testing.assert_allclose(in_view(np.array(rows)), seen, atol=1e-9)

    def test_one_look(self):
        import numpy as np
        from research.looks.run import looks, place
        good, bad = self.row()[1], self.row(**{"puck.right": 0., "stick.right": 0.})[1]
        gone = self.row(close_control=0)[1]
        z = np.array([gone] * 4 + [bad] * 10 + [good] * 10 + [gone] * 9)
        one, = looks(z)
        self.assertEqual((one["start"], one["n"], one["ready"], one["shot"]), (4, 20, 10, False))
        self.assertEqual((one["got"][0][0], one["faults"][:, 2].sum()), (10, 10))
        shot, = looks(z, [16])
        self.assertEqual((shot["n"], shot["ready"], shot["shot"]), (13, 3, True))       # the decision of the swing counts
        early, = looks(z, [16], 10)
        self.assertEqual((early["n"], early["ready"], early["shot"]), (3, 0, True))
        self.assertEqual(list(looks(z, [6], 10)), [])                                   # nothing is left before the windup
        np.testing.assert_allclose(place(good[None])[0], (1.3, 1.5, 0))                 # it lies right already
        side, ahead, away = place(bad[None])[0]
        self.assertTrue(.3 < away < .8 and side > .2)
        self.assertAlmostEqual(float(np.hypot(side, ahead - 1.5)), away)


if __name__ == "__main__":
    unittest.main()
