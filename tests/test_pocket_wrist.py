"""The pocket wrist must fit the league, move the arm within its limits and leave the pickup to Gather."""
from pathlib import Path
import json
import random
import unittest

from phl_brains import compile_brain
from phl_brains.sensors import blank
from research.approach import make_feet
from research.pocket_wrist import make_pocket

try:
    import numpy as np
except ImportError:
    np = None
HERE = Path(make_pocket.__file__).parent
FILES = [(p, f) for p in make_feet.FORMATS for f in make_pocket.FILES]


def saved(players, feet):
    return (HERE / f"{players}-{feet}.brain.json").read_text(encoding="utf-8")


def seen(rng, **more):
    """A decision on the ice with the puck somewhere near the blade."""
    x = blank()
    side, ahead = rng.uniform(-1, 1), rng.uniform(.5, 2)
    x.update({"time": 5, "remaining": 20, "stamina": 1, "hand": 1, "speed": 6, "vf": 6, "attack_ahead": .8, "attack_right": .6,
              "puck.right": side, "puck.ahead": ahead, "puck.distance": (side ** 2 + ahead ** 2) ** .5, "puck.vf": rng.uniform(3, 9), "puck.speed": 6,
              "stick.right": side + rng.uniform(-.5, .5), "stick.ahead": ahead, "stick.gap": .5, "goal.distance": 30, "goal.ahead": 28, "goal.right": 10,
              "wall.distance": 8, "close_control": 1})
    x.update(more)
    return x


class PocketTest(unittest.TestCase):
    def test_the_files_are_what_the_generator_writes(self):
        for players, feet in FILES:
            brain = make_pocket.build(players, feet)
            self.assertEqual(json.dumps(brain, separators=(",", ":")) + "\n", saved(players, feet))
            compile_brain(saved(players, feet))
            self.assertLessEqual(make_pocket.nodes(brain), 512)
            self.assertLess(len(saved(players, feet)), 65_536)

    def test_the_old_drill_on_the_page(self):
        def gap(path):
            return round(json.loads(path.read_text(encoding="utf-8"))["overall"]["candidate"]["gap_m"], 2)
        page = (HERE / "README.md").read_text(encoding="utf-8")
        self.assertIn("ends 0.94 metres from the puck in the teams files and 1.01 in the 1v1 files", page)
        self.assertEqual([gap(HERE / f"{p}-{f}.dev.json") for p, f in FILES], [{"teams": .94, "alone": 1.01}[p] for p, _ in FILES])
        self.assertIn("Gather Lines](../line_pickup/README.md) has 0.86 and [Cradle Lines](../cradle_lines/README.md) 0.93", page)
        self.assertEqual(gap(HERE.parent / "line_pickup" / "gather-lines.dev.json"), .86)
        self.assertEqual(gap(HERE.parent / "cradle_lines" / "cradle-lines.dev.json"), .93)

    def test_one_network_of_league_size(self):
        layers = json.loads((HERE / "weights.json").read_text(encoding="utf-8"))
        self.assertEqual([(len(q["weights"][0]), len(q["bias"]), q["activation"]) for q in layers], [(32, 32, "tanh"), (32, 32, "tanh"), (32, 10, "linear")])

    def test_the_arm_never_moves_faster_than_its_limits(self):
        """Also when he gets the puck, loses it, or a rival comes near."""
        rng = random.Random(4)
        for players, feet in FILES:
            brain, memory, last = compile_brain(saved(players, feet)), (0.,) * 8, None
            for k in range(400):
                phase = k // 20 % 4
                x = seen(rng) if phase in (0, 2) else seen(rng, **{"close_control": 0, "stick.gap": 1.3 if phase == 1 else 3, "threat": 3 if phase == 1 else .3})
                x["base.roll"], x["base.pitch"], x["base.yaw"] = last or (0, 40, 0)
                out = brain.step(x, memory)
                arm, memory = [out.controls[c] for c in ("roll", "pitch", "yaw")], out.memory
                if last:
                    for new, old, limit in zip(arm, last, (1, 11.5, 17)):
                        self.assertLessEqual(abs(new - old), limit + 1e-6, (players, feet, k))
                last = arm

    def test_the_wrist_uses_its_network_with_the_puck(self):
        brain, memory, x = compile_brain(saved("alone", "none")), (0.,) * 8, seen(random.Random(1))
        x.update({"base.pitch": 40, "base.yaw": 10})
        first = brain.step(x, memory)
        self.assertNotEqual(brain.step(x, first.memory).controls["pitch"], 40)
        self.assertEqual(brain.step({**x, "goal.distance": 15}, first.memory).controls["pitch"], 40)        # near the net the stick is not his

    def test_the_page_tells_the_game(self):
        page = (HERE / "README.md").read_text(encoding="utf-8").replace("**", "")
        game = json.loads((HERE / "game.json").read_text(encoding="utf-8"))
        for feet, side, words in (("none", "both sides", "Cradle, both sides"), ("inside", "stick side", "Inside, stick side")):
            r = game[feet][side]
            self.assertIn("| {} | {} | {:.1f}% | {:.1f}% | {:.1f}% | {:.1f}% |".format(words, r["starts"], *(r["control"][k]["last 0.15 s"] for k in ("old", "reach", "touch", "pocket"))), page)
        r = game["none"]["both sides"]
        for name, words in ("old", "Old hands"), ("reach", "Reach"), ("touch", "Touch"), ("pocket", "Pocket"):
            v = [x for k, x in r["control"][name].items() if k != "last 0.15 s"]
            self.assertIn(f"| {words} | " + " | ".join(f"{x:.0f}%" for x in v) + " |", page)
        self.assertIn("{:.0f} points more control than the old hands [{:.0f}, {:.0f}]".format(*r["whole"]["pocket - old"]), page)
        self.assertIn("{:.0f} less than Touch [{:.0f}, {:.0f}]".format(*(-r["whole"]["pocket - touch"][k] for k in (0, 2, 1))), page)
        moves = game["none"]["the stick"]
        self.assertIn("It changes its direction {:.1f} times per second, Touch {:.1f} times and the old hands {:.1f}".format(
            *(moves[k]["changes"] for k in ("pocket", "touch", "old"))), page)

    def test_the_page_tells_the_results(self):
        page = (HERE / "README.md").read_text(encoding="utf-8").replace("**", "")
        final = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["drill"]["packs 9-12"]
        for feet, words in ("none", "Cradle"), ("inside", "Inside"):
            for side, name in ("both sides", "both sides"), ("net on the stick side", "stick side"), ("net on the other side", "other side"):
                r = final[f"feet {feet}, aim slides"][side]["control in the last 150 ms, %"]
                row = "| {} | {} | {}% | {}% | {}% | {:+} [{}, {}] |".format(words, name, r["old"], r["touch"], r["pocket"], *r["pocket - old"])
                self.assertIn(row.replace("-", "−"), page)

    @unittest.skipIf(np is None, "Requires NumPy")
    def test_fast_rinks_read_a_file_like_the_league_does(self):
        from phl_brains import CONTROLS
        from research.pocket_wrist import rink
        rng, n = random.Random(2), 8
        for players, feet in FILES:
            many, one = rink.Brains(saved(players, feet), n), compile_brain(saved(players, feet))
            memory = [(0.,) * 8] * n
            for _ in range(30):
                rows = [seen(rng, close_control=float(rng.random() < .8), **{"stick.gap": rng.uniform(.2, 2)}) for _ in range(n)]
                base = np.array([[0, 1, 0, 0, 0, 0, rng.uniform(0, 60), rng.uniform(-40, 40)] for _ in range(n)])
                fast = many.step({k: np.array([r[k] for r in rows]) for k in rink.SEEN}, base)
                for i, r in enumerate(rows):
                    out = one.step({**r, **{f: rink.NOBODY[f] for f in rink.NOBODY}, "pressure": 120., "threat": 120., "mate_gap": 120.,
                                    **{"base." + c: float(base[i, j]) for j, c in enumerate(CONTROLS)}}, memory[i])
                    memory[i] = out.memory
                    np.testing.assert_allclose(fast[i], [out.controls[c] for c in CONTROLS], atol=1e-9)
                np.testing.assert_allclose(many.memory.T, memory, atol=1e-9)

    @unittest.skipIf(np is None, "Requires NumPy")
    def test_fast_touch_is_touch(self):
        from examples.craft import pairs
        from research.pocket_wrist.touch import Touch
        d, touch, n = pairs.data(), Touch(), 12
        j = np.flatnonzero(d["test"][:, 2] == pairs.NAMES.index("touch"))[0]
        seen, move, arm, before, memory = d["obs"][:n, j], d["move"][:n, j], d["arm"][:n, j], d["pre"][:n], touch.fresh(n)
        for k in range(24):
            arm, memory = touch.step(seen[:, k], before, arm, move[:, k, :5], memory)
            np.testing.assert_allclose(arm, move[:, k, 5:], atol=1e-3)
            before = seen[:, k, 13:15]


if __name__ == "__main__":
    unittest.main()
