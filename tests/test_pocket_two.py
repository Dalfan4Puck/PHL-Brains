"""Pocket 2 must fit the league, keep the arm within its limits and leave the pickup to Gather. The forecast must know the game's rule."""
from pathlib import Path
import json
import math
import random
import unittest

from phl_brains import compile_brain
from research.approach import make_feet
from research.pocket_two import make_pocket_two
from research.pocket_wrist import make_pocket
from tests.test_pocket_wrist import FILES, seen

try:
    import numpy as np
except ImportError:
    np = None
HERE = Path(make_pocket_two.__file__).parent


def saved(players, feet):
    return (HERE / f"{players}-{feet}.brain.json").read_text(encoding="utf-8")


class PocketTwoTest(unittest.TestCase):
    def test_the_files_are_what_the_generator_writes(self):
        for players, feet in FILES:
            self.assertEqual(make_pocket_two.text(players, feet), saved(players, feet))
            brain = json.loads(saved(players, feet))
            compile_brain(saved(players, feet))
            self.assertLessEqual(make_pocket.nodes(brain), 512)
            self.assertLess(len(saved(players, feet)), 65_536)
            self.assertEqual([(len(q["weights"][0]), len(q["bias"])) for q in brain["network"]["layers"]], [(32, 32), (32, 32), (32, 11)])

    def test_the_arm_never_moves_faster_than_its_limits(self):
        """Also when he gets the puck, loses it, or a rival comes near."""
        rng = random.Random(4)
        for players, feet in FILES:
            brain, memory, last = compile_brain(saved(players, feet)), (0.,) * 8, None
            for k in range(400):
                phase = k // 20 % 4
                away = {"close_control": 0, "stick.gap": 1.3 if phase == 1 else 3, "threat": 3 if phase == 1 else .3}
                x = seen(rng, **({} if phase in (0, 2) else away))
                x["base.roll"], x["base.pitch"], x["base.yaw"] = last or (0, 40, 0)
                out = brain.step(x, memory)
                arm, memory = tuple(out.controls[c] for c in ("roll", "pitch", "yaw")), out.memory
                if last:
                    for now, before, limit in zip(arm, last, (1, 11.5, 17)):
                        self.assertLessEqual(abs(now - before), limit + 1e-6)
                last = arm

    def test_his_own_number_is_only_there_with_the_puck(self):
        brain, rng = compile_brain(saved("alone", "none")), random.Random(1)
        self.assertEqual(brain.step(seen(rng), (0.,) * 8).memory[1], 0)
        self.assertNotEqual(brain.step(seen(rng), (0., 0., 72., 0., 40., 0., 0., 0.)).memory[1], 0)

    def test_the_page_tells_the_results(self):
        page = (HERE / "README.md").read_text(encoding="utf-8").replace("**", "")
        final = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["the check, 252 fresh starts"]
        near = lambda v: math.floor(v + .5)
        whole = lambda v: f"{near(v)}%" if v is not None else ""
        for feet, side in ("cradle", "both sides"), ("inside", "stick side"):
            for judge in "forecast", "forecast, only the net kept out of the training", "pond", "pond, aim slides":
                r = final[feet][judge][side]
                row = " | ".join(whole(r["end"].get(k, [None])[0]) for k in ("old", "reach", "touch", "pocket", "pocket 2"))
                more = "{:+} [{}, {}]".format(*map(near, r["pocket 2 minus"]["touch"])).replace("-", "\u2212")
                self.assertIn(f"{row} | {more} |".replace("|  |", "| |"), page)

    def test_the_page_tells_what_the_game_said(self):
        page = (HERE / "README.md").read_text(encoding="utf-8").replace("**", "")
        doc = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        game, near = doc["what the game said"], lambda v: str(math.floor(v + .5))
        turns = game["turns, control in the last 0.15 s, third run"]
        for side, r in turns.items():
            self.assertRegex(page, rf"(?i)\| {side}, {r['starts']} starts \| .* \| {r['pocket 2']}% \| {r['touch']}% \|")
        for side, r in game["G089 alone, every run, starts 31, 31, 30 and 18, 18, 17"].items():
            self.assertIn(" | game | " + " | ".join(", ".join(map(near, v)) + "%" for v in r.values()) + " |", page)
            feet, where = side.split(", ")
            end = doc["Codex's starts"][feet]["forecast"][f"G089, {where}"]["end"]
            self.assertIn("| forecast | " + " | ".join(near(end[k]) + "%" for k in r) + " |", page)
        match = game["12 shifts against Gather, Pocket 2 and Gather"]
        (ours, theirs), (a, b), (c, d) = match["control, s"], match["shots"], match["on target"]
        self.assertIn(f"for {ours:.1f} seconds, Gather for {theirs:.1f}. He won 2–1, with {a} shots against {b} and {c} against {d} on target", page)
        open_ice = game["open ice at 6 to 8.2 m/s"]
        self.assertIn(f"{open_ice['blade']} m | {open_ice['puck across'] / open_ice['seconds']:.2f} | {ours / 12:.1f} s |", page)

    @unittest.skipUnless(np, "needs NumPy")
    def test_the_pickup_is_still_gathers(self):
        rng, keys = np.random.default_rng(0), lambda f: np.column_stack([np.rint(np.clip(f[:, :2], -1, 1)), f[:, 2:5] >= .5])
        x = np.zeros((4000, 32))
        right, ahead = rng.uniform(-4, 4, 4000), rng.uniform(.5, 8, 4000)
        far = np.hypot(right, ahead)
        x[:, :7] = np.column_stack([right, ahead, right / far, ahead / far, far, np.minimum(far, 4.78), np.arctan2(right + .43, ahead - .25)])
        x[:, 8], x[:, 11], x[:, 12], x[:, 13] = 6, rng.uniform(-3, 6, 4000), 3, .9
        x[:, 17], x[:, 18], x[:, 31] = .3, 1.6, right
        teacher = make_feet.named("none", "teams")["network"]["layers"]
        for feet in make_pocket.FILES:
            mine = json.loads((HERE / f"weights-{feet}.json").read_text(encoding="utf-8"))
            self.assertGreater((keys(answers(mine, x)) == keys(answers(teacher, x[:, :17]))).mean(), .95)

    @unittest.skipUnless(np, "needs NumPy")
    def test_control_needs_a_touch(self):
        from research.pocket_two.foresee import custody
        near, tap = np.ones((1, 80), bool), np.zeros((1, 80), bool)
        self.assertEqual(custody(tap, near).sum(), 0)
        tap[0, 10], near[0, 20] = True, False
        self.assertEqual(np.flatnonzero(custody(tap, near)[0]).tolist(), [t for t in range(10, 41) if t != 20])


def answers(layers, x):
    for q in layers:
        x = x @ np.array(q["weights"]).T + q["bias"]
        x = np.tanh(x) if q["activation"] == "tanh" else x
    return x


if __name__ == "__main__":
    unittest.main()
