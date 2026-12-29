"""Pickup v2: the files are the published ones, the skater follows the game's rules, and four useless brains score badly.

    python -m unittest benchmarks/v2/test_drill.py
"""
from collections import Counter
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
import hashlib
import json
import re
import sys
import unittest

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parents[1]
sys.path.insert(0, str(ROOT))
from phl_brains import compile_brain                                    # noqa: E402

np = find_spec("numpy")
if np:
    import numpy as np
    spec = spec_from_file_location("pickup_v2", FOLDER / "drill.py")
    v2 = sys.modules["pickup_v2"] = module_from_spec(spec)
    spec.loader.exec_module(v2)

STANDING = [0., 0., 0., 0., 0., 1., 1., -.5, .645, 2.65, 0., 0., 0., 0, 0, 0, 0, 0, 0]    # at centre ice, facing +z, stick up in front


def skater(hand=1, **change):
    row = dict(zip("x z vx vz fx fz bar bx by bz bvx bvy bvz sprint slide stop strafe drive roll".split(), STANDING))
    row.update(change)
    return v2.Skater(hand, list(row.values()), list(row.values()))


def still(x, z):
    """A start with a resting puck and a skater who has stood still for a second."""
    return v2.Start("G000-s1", "slow", 1, np.tile(np.array(STANDING), (34, 1)), np.tile([x, .077, z, 0, 0, 0.], (34, 1)))


@unittest.skipUnless(np, "Pickup v2 needs NumPy")
class Files(unittest.TestCase):
    def test_the_files_are_the_published_ones(self):
        frozen = json.loads((FOLDER / "scores.json").read_text(encoding="utf-8"))
        for name, digest in frozen["files"].items():
            self.assertEqual(hashlib.sha256((FOLDER / name).read_bytes()).hexdigest(), digest, name)

    def test_training_and_published_starts_come_from_different_games(self):
        games = {s: [int(re.fullmatch(r"G(\d+)-[rs]\d+", x.id)[1]) for x in v2.starts(s)] for s in ("train", "dev")}
        self.assertLessEqual(max(games["train"]), 120)
        self.assertTrue(set(games["dev"]) <= set(range(121, 131)))
        for split in games:
            self.assertEqual(len({x.id for x in v2.starts(split)}), len(games[split]))
            pools = Counter(x.pool for x in v2.starts(split))
            self.assertEqual(pools["slow"], pools["race"])

    def test_slow_pucks_start_out_of_reach(self):
        for x in v2.starts("train") + v2.starts("dev"):
            self.assertEqual(len(x.past), 34)
            self.assertEqual(len(x.puck), 52 if x.pool == "race" else 34)
            if x.pool == "slow":
                apart, pace = np.hypot(*(x.puck[33, [0, 2]] - x.past[33, :2])), np.hypot(*x.puck[33, [3, 5]])
                self.assertTrue(2.99 < apart < 9.01 and pace < 4.01, x.id)


@unittest.skipUnless(np, "Pickup v2 needs NumPy")
class Rules(unittest.TestCase):
    def test_a_brake_does_not_end_a_sprint_but_a_slide_does(self):
        me = skater(vz=5.)
        me.step([0, 0, 1, 0, 1], 0, 40, 0, .03)
        self.assertEqual(me.keys[0], 1)
        self.assertAlmostEqual(me.bar, 1 - .714*.03)
        me.step([0, 1, 1, 1, 0], 0, 40, 0, .03)
        self.assertEqual(me.keys[0], 0)
        self.assertAlmostEqual(me.bar, 1 - .714*.03 + .003)

    def test_a_sprint_needs_a_quarter_of_the_bar(self):
        me = skater(bar=.25)
        me.step([0, 1, 1, 0, 0], 0, 40, 0, .03)
        self.assertEqual(me.keys[0], 0)
        me.step([0, 1, 1, 0, 0], 0, 40, 0, .03)
        self.assertEqual(me.keys[0], 1)

    def test_the_stick_hangs_from_the_other_hand(self):
        for hand in (-1, 1):
            me = skater(hand)
            for _ in range(4):
                me.step([0, 0, 0, 0, 0], 0, 36, 0, .03)
            side, ahead, up = me.seen(me.tip)
            self.assertAlmostEqual(side, -.5*hand, delta=.02)
            self.assertAlmostEqual(ahead, .3 + 2.5*np.cos(np.radians(36)), delta=.02)
            self.assertAlmostEqual(up, .03, delta=.01)

    def test_skating_matches_the_real_intervals(self):
        table = ROOT / "examples" / "retrieval" / "check.csv.gz"
        if not table.exists():
            self.skipTest("needs examples/retrieval/check.csv.gz")
        rows, off = np.loadtxt(table, delimiter=",", max_rows=400), []
        for r in rows:
            vr, vf, turn = r[:3]*[3, 6, 2]
            last, (strafe, drive, sprint, slide, stop) = r[4:7], r[7:12]
            sprint = float(sprint and not slide and r[3] > (0 if last[0] else .25))
            now = np.array([vr, vf, turn])
            for _ in range(3):
                now = now + np.array(v2.push(*now, last, strafe, drive, sprint, slide, stop))/30
                last = sprint, slide, stop
            off.append(np.abs(now - r[:3]*[3, 6, 2] - r[12:]/[1, 2, 2]))
        self.assertTrue((np.mean(off, 0) < [.03, .05, .03]).all(), np.mean(off, 0))

    def test_a_free_puck_slows_down_and_dies_at_the_boards(self):
        puck = (0., .077, 0., 4., 0., 0.)
        for _ in range(30):
            puck = v2.slide(puck, 1/30)
        self.assertAlmostEqual(puck[3], 4*np.exp(-.302), places=3)
        puck = (22.2, .077, 0., 9., 0., 5.)
        for _ in range(6):
            puck = v2.slide(puck, 1/30)
        self.assertTrue(-2 < puck[3] < 0 and puck[5] > 4.5)

    def test_the_blade_is_long_and_thin(self):
        def near(x, y, z):                              # the blade lies along z, its face looks along x
            return v2.meets((0, .03, 0), (1, 0), (x, y, z), (0, .03, 0), (1, 0), (x, y, z), 3)
        self.assertTrue(near(.29, .077, 0) and near(0, .077, .54) and near(0, .03, 0))
        self.assertFalse(near(.31, .077, 0) or near(0, .077, .56) or near(0, .7, 0))
        self.assertFalse(v2.meets((0, .25, 0), (1, 0), (0, .077, 0), (0, .25, 0), (1, 0), (0, .077, 0), 3))
        self.assertTrue(v2.meets((0, .03, 0), (1, 0), (-.5, .077, 0), (0, .03, 0), (1, 0), (.6, .077, 0), 3))


@unittest.skipUnless(np, "Pickup v2 needs NumPy")
class Brains(unittest.TestCase):
    def play(self, path, pool="slow", count=15):
        brain = compile_brain(path.read_bytes())
        return v2.table([v2.run(s, brain) for s in [x for x in v2.starts("train") if x.pool == pool][:count]])

    def test_a_parked_a_hovering_and_a_sliding_brain_get_nothing(self):
        for name in ("parker", "hoverer", "slider"):
            with self.subTest(name):
                self.assertEqual(self.play(FOLDER / "cheats" / f"{name}.brain.json")["points"], 0)

    def test_gather_beats_edge_by_far(self):
        gather, edge = (self.play(ROOT / p) for p in ("examples/gather.brain.json", "phl_brains/starters/edge.brain.json"))
        self.assertGreater(gather["points"], edge["points"] + 15)
        self.assertGreater(edge["waited_s"], gather["waited_s"])

    def aim(self, **more):
        rule = dict(set=dict(yaw=0, pitch=36, roll=0, drive=0, strafe=0, sprint=0, pivot=0, brake=0) | more)
        return compile_brain(json.dumps(dict(format="phl.skater.v1", name="Aim", rules=[rule])).encode())

    def test_a_blade_lowered_onto_the_puck_is_soft_unless_he_slides(self):
        r = v2.run(still(-.5, 2.32), self.aim())
        self.assertTrue(r.soft and r.points > 85, r)
        r = v2.run(still(-.5, 2.32), self.aim(pivot=1))
        self.assertTrue(r.met and not r.soft and r.points == 0, r)

    def test_the_same_start_gives_the_same_result(self):
        brain, s = self.aim(drive=1), v2.starts("train")[1]
        self.assertEqual(v2.run(s, brain), v2.run(s, brain))

    def test_scores_are_the_published_ones(self):
        table = json.loads((FOLDER / "scores.json").read_text(encoding="utf-8"))
        first = {e["name"]: e["first_ten"] for e in table["entries"]}
        for name in ("Edge", "Gather"):
            path = ROOT / ("examples/gather.brain.json" if name == "Gather" else "phl_brains/starters/edge.brain.json")
            brain = compile_brain(path.read_bytes())
            for s, points in zip(v2.starts("train")[:10], first[name]):
                self.assertAlmostEqual(v2.run(s, brain).points, points, delta=.1, msg=f"{name} {s.id}")


if __name__ == "__main__":
    unittest.main()
