"""The slow rink as a judge: its starts are no exam, its counts are those of the game's tapes, and a short shift goes through all of it."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    from research.brain import exam, foretell, ways
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(np, "NumPy is not installed")
class Counting(unittest.TestCase):
    def test_run_1_has_the_published_counts(self):
        rows = json.loads((foretell.HERE / "run1-game.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 56)
        d = np.array([r["ways"] for r in rows if r["start"] <= "D02"]).sum(0)
        self.assertEqual(d[:, :4].tolist(), [[81, 21, 25, 40], [100, 51, 61, 65]])       # research/loose_puck/counts.json
        self.assertEqual(d[:, 4:].tolist(), [[59, 13], [56, 5]])

    def test_the_counts_of_a_row(self):
        row = dict(open=True, nearest=True, ahead=1., height=.1, puck_speed=2., frame=40, control=3, hit=20, high_all=False, native_ticks=12, blade_gap=1., best_gap=.3, blade_y=.1, speed=5.)
        c = foretell.stick([row, row | dict(hit=None), row | dict(control=None, high_all=True), row | dict(open=False), row | dict(frame=3)])
        self.assertEqual([c[k] for k in ("ways", "both", "hit", "control", "easy", "high")], [4, 2, 3, 3, 3, 1])

    def test_the_yardstick_adds_up_pairs(self):
        team = dict(soft_control=100, soft_shots=1, soft_targets=0, transfers=0, soft_chances=.1, jam=0)
        game = {(r["lineup"], r["start"], r["side"]): r for r in json.loads((foretell.HERE / "zero.json").read_text(encoding="utf-8"))}
        with tempfile.TemporaryDirectory() as folder:
            for side in (0, 1):
                (Path(folder) / f"stock-2v2-D01-{side}-1.json").write_text(json.dumps(dict(name="2v2", start="D01", side=side, teams=[team, team])), encoding="utf-8")
            y = foretell.Yardstick(Path(folder))
        want = sum(game["2v2", "D01", s]["mine"]["controlTicks"] for s in (0, 1)) / 200
        self.assertAlmostEqual(y.ratio("controlTicks", "house"), want)
        self.assertEqual(y.ratio("controlTicks", "one"), 0)


@unittest.skipUnless(np, "NumPy is not installed")
class Starts(unittest.TestCase):
    def test_no_exam_and_a_man_on_his_way(self):
        some = ways.ways()
        self.assertEqual(len(some), 200)
        self.assertEqual(len({p.id for _, p, _ in some}), 200)
        self.assertEqual(len({p.digest() for _, p, _ in some}), 200)
        for line, p, side in some:
            game = int(p.id.split("-G")[1][:3])
            self.assertTrue(59 <= game <= 84 or 90 <= game <= 104, p.id)
            self.assertTrue(p.id.startswith("WAY-") and p.focus // 5 == side and p.roles[p.focus] in (1, 2))
            self.assertEqual([int((p.roles[a:a + 4] > 0).sum()) for a in (0, 5)], [int(line[0]), int(line[2])])


    def test_the_whole_shifts_are_no_exam_and_come_from_both_sides(self):
        some = foretell.whole_starts()
        self.assertEqual(len(some), 40)
        self.assertEqual(len({p.id for _, p, _ in some}), 20)
        self.assertEqual({(name, side) for name, _, side in some[:20]}, {(name, side) for name in foretell.STOCK for side in (0, 1)})
        self.assertFalse([p.id for _, p, _ in some if p.id.startswith(("EXAM", "D0"))])

    def test_run_1_beside_its_forecast(self):
        said = []
        game, fits = foretell.compare("run1", said.append)
        self.assertEqual([k for k, v in fits.items() if not v], ["puck as the one against three or four, s a minute", "goals against, all shifts"])
        self.assertEqual((game["shots against, all shifts"], game["goals against, all shifts"]), (41, 2))
        self.assertIn("56 shifts in the game. 12 of 14 numbers", said[0])

    def test_run_2_beside_its_forecast(self):
        game, fits = foretell.compare("run2", lambda word: None)
        self.assertEqual([k for k, v in fits.items() if not v], ["puck there, s a minute", "stuck, s a minute for each skater"])
        self.assertEqual((len(fits), game["goals for, all shifts"], game["goals against, all shifts"], game["shots against, all shifts"]), (21, 1, 1, 32))
        self.assertEqual(game["of them control and a real hit"], round(46 / 78, 3))

    def test_a_small_tape_is_enough_for_the_hits(self):
        ends = np.cumsum([foretell.timing(t) for t in range(3)]) - 1
        ticks = np.random.default_rng(0).normal(size=(10, 623)).astype("f4")
        b = np.concatenate([np.zeros((1, 10, 48), "f4"), ticks[ends, 19:619].reshape(3, 10, 60)[:, :, :48]])
        back = foretell.raw_ticks(foretell.small_tape(ticks) | dict(b=b))
        men, was = (x[:, 19:619].reshape(10, 10, 60) for x in (back, ticks))
        self.assertTrue((back[:, :19] == ticks[:, :19]).all() and (men[:, :, 48:] == was[:, :, 48:]).all() and (men[ends] == was[ends]).all())
        self.assertFalse(np.delete(men, ends, 0)[:, :, :48].any())

    def test_the_table_beside_the_reference(self):
        known = json.loads((foretell.HERE / "stick-reference.json").read_text(encoding="utf-8"))
        for kind, n in (("way", 200), ("whole", 40)):
            starts = {f"{p.id}-{side}" for _, p, side in (ways.ways() if kind == "way" else foretell.whole_starts())}
            for name, rows in known[kind].items():
                self.assertEqual(set(rows), starts, (kind, name))
                self.assertEqual(len(rows), n)
        said = []
        team = dict(first=None, controlTicks=0, shots=0, targets=0, gf=0, transfers=0, chances=0.)
        with tempfile.TemporaryDirectory() as folder:
            for k, (_, p, side) in enumerate(ways.ways()):
                teams = [team | dict(first=20, controlTicks=50) if s == side else team for s in (0, 1)]
                (Path(folder) / f"way-{k:03d}-1.json").write_text(json.dumps(dict(start=p.id, side=side, frames=150, races=[], teams=teams)), encoding="utf-8")
            out = foretell.stick_table(Path(folder), says=said.append)
        self.assertEqual(out["This one"]["first"], [200, 0])
        self.assertEqual(out["This one"]["puck"], [100, 0])
        self.assertIn("200 of 200 (100%)", "\n".join(said))


@unittest.skipUnless(np, "NumPy is not installed")
class Papers(unittest.TestCase):
    """No number without its brain, no forecast without all its shifts, no game file without its exam."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.said = Path(folder.name), []

    def call(self, *words):
        with mock.patch.object(sys, "argv", ["foretell", *map(str, words)]):
            foretell.main()

    def write(self, file, **row):
        (self.folder / file).write_text(json.dumps(row), encoding="utf-8")

    def places(self, some, **more):
        """Made-up shifts in the rink on these places of the exam, and one of the house teams for the yardstick."""
        team = dict(soft_control=600, controlTicks=700, soft_shots=1, shots=1, soft_targets=0, transfers=2, soft_chances=.1, chances=.1, jam=1)
        self.write("stock-1v1-D01-0-1.json", name="1v1", start="D01", side=0, teams=[team, team])
        for name, start, side in some:
            row = dict(name=name, start=start, side=side, frames=900, roles=[1, 1, 0, 0, 3] * 2, teams=[team, team])
            self.write(f"exam-{name}-{start}-{side}-1.json", **row, **more)

    def test_a_folder_keeps_to_one_brain(self):
        who = dict(brain="a", way="calm", player={})
        jobs = [("exam-1v1-D01-0-1", "1v1", "D01", 0, 1, None)]
        self.write(jobs[0][0] + ".json", **who, start="D01", seconds=30, laws="new")
        if torch:
            foretell.run(jobs, self.folder, says=self.said.append, who=who)     # nothing to play and nothing to say
            self.assertEqual(self.said, [])
            for other, seconds in ((dict(brain="b"), 30), (dict(way="odd"), 30), (dict(player=dict(numb=True)), 30), ({}, 5)):
                with self.assertRaisesRegex(SystemExit, "Two kinds of shifts"):
                    foretell.run(jobs, self.folder, seconds=seconds, says=self.said.append, who=who | other)
            self.write(jobs[0][0] + ".json", start="D01", laws="new")           # as the shifts were written before
            foretell.run(jobs, self.folder, says=self.said.append, who=who)
            self.assertIn("1 older shifts", self.said[0])
        self.assertEqual(foretell.who_played([who, who], "here"), who)

    def test_the_table_knows_the_brain_from_the_shifts(self):
        self.places(exam.plan(), brain="a", way="calm")
        few = foretell.forecast
        with mock.patch.object(foretell, "forecast", lambda *a: few(*a, n=20, says=None)):
            self.call("table", "--out", self.folder)
        self.assertEqual(json.loads((self.folder / "forecast.json").read_text(encoding="utf-8"))["sha256"]["brain"], "a")
        self.write("other.npz")
        with self.assertRaisesRegex(SystemExit, "is not the brain that played"):
            self.call("table", "--out", self.folder, "--brain", self.folder / "other.npz")

    def test_no_forecast_from_half_an_exam(self):
        self.places(exam.plan()[1:-2])
        with self.assertRaisesRegex(SystemExit, "3 of the 56 places"):
            foretell.forecast(self.folder, says=None, n=20)
        self.places(exam.plan())
        out = foretell.forecast(self.folder, says=None, n=200)
        self.assertEqual(out["lines"]["goals for, all shifts"]["shifts"], 56)
        self.assertTrue(all(.75 < v["inside"] <= 1 for v in out["lines"].values()))

    def test_compare_says_what_is_missing(self):
        for file in ("run1-game.json", "run2-game.json", "forecast-run1.json", "forecast-run2.json"):
            (self.folder / file).write_bytes((foretell.HERE / file).read_bytes())
        lines = json.loads((self.folder / "forecast-run2.json").read_text(encoding="utf-8"))["lines"]
        with mock.patch.object(foretell, "HERE", self.folder):
            foretell.compare("run2", self.said.append)
            self.assertNotIn("Left out", "".join(self.said))
            self.assertNotIn("Not the same", "".join(self.said))                # the frozen forecasts were complete
            foretell.compare("run1", self.said.append)
            self.assertIn("Left out", self.said[-1])
            self.assertEqual(self.said[-1].count("; "), 1)
            self.write("forecast-run2.json", lines={k: v | dict(inside=.9) for k, v in lines.items()})
            foretell.compare("run2", self.said.append)
            self.assertIn("19 of 21 numbers in their range of 8 in 10, 18.9 were to be expected", "".join(self.said))
            self.write("forecast-run2.json", lines=lines | {"shots for, all shifts": lines["shots for, all shifts"] | dict(shifts=28)})
            foretell.compare("run2", self.said.append)
            self.assertIn("shots for, all shifts (28 and 56)", self.said[-1])

    def test_the_book_takes_one_whole_exam(self):
        with mock.patch.object(foretell, "HERE", self.folder):
            with self.assertRaisesRegex(SystemExit, "needs --name"):
                self.call("book", "--tapes", self.folder)
            with self.assertRaisesRegex(SystemExit, "No marks"):
                self.call("book", "--name", "x", "--tapes", self.folder)
            for a, b in ((dict(brain="a"), dict(brain="b")), (dict(brain="a"), dict(brain="a", way=dict(name="calm")))):
                self.write("1v1-D01-red.json", **a)
                self.write("1v1-D01-blue.json", **b)
                with self.assertRaisesRegex(SystemExit, "more than one brain or more than one way"):
                    self.call("book", "--name", "x", "--tapes", self.folder)
            self.assertFalse((self.folder / "x-game.json").exists())

    def test_one_seed_for_the_sticks(self):
        with self.assertRaisesRegex(SystemExit, "one seed"):
            self.call("stick", "--seeds", 1, 2, "--out", self.folder)


@unittest.skipUnless(np and torch, "PyTorch is not installed")
class ShortShift(unittest.TestCase):
    def test_one_second_for_a_brain_and_for_the_house_player(self):
        from research.brain import net
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as folder:
            for brain in (net.Brain(d=32, layers=1, cells=32).eval(), None):
                foretell.run(foretell.way_shifts(brain, [1], seconds=1)[:1], Path(folder) / str(brain is None), seconds=1, says=lambda *a, **k: None,
                             who=dict(brain="a", way="calm", player={}))
                r, = foretell.load(Path(folder) / str(brain is None), "way")
                self.assertEqual(r["frames"], 30)
                self.assertEqual([r[k] for k in ("brain", "way", "player", "seconds", "laws")], ["a", "calm", {}, 1, "new"])
                self.assertEqual(foretell.small(r)["seconds"], 1)
                self.assertTrue(all(q["frame"] + 15 < 30 for q in r["races"]))


if __name__ == "__main__":
    unittest.main()
