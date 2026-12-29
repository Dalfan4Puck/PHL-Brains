"""Keep the small challenge reproducible without credentials or a renderer."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from phl_brains import FIELDS, compile_brain
from phl_brains.__main__ import load, main, starter
from phl_brains.challenge import bench
from phl_brains.challenge.bench import DATA, REFERENCE, display, evaluate, reference
from phl_brains.challenge.data import find, manifest, clips, fingerprint, START, LAST
from phl_brains.challenge.motion import boards
from phl_brains.challenge.race import Outcome, Race, run
from phl_brains.challenge.viewer import render
from examples import scoreboard, train_pickup
from examples.scoreboard import PATH


RUSH = Outcome(True, .5, .4, 6., False, False, False)


def invented(trial):
    """Replace every replay with one made-up race that sits in all four slices."""
    race = SimpleNamespace(id="E08-01", group="E08", tags=bench.TAGS)
    return patch.multiple(bench, clips=lambda split: [None], Race=SimpleNamespace(load=lambda clip: race),
                          run=lambda _, brain: SimpleNamespace(score=trial(brain)))


def shown(report):
    with redirect_stdout(io.StringIO()) as out:
        display(report)
    return out.getvalue()


class Challenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clip = find("E09-46")
        cls.race = Race.load(cls.clip)

    def test_manifest(self):
        self.assertEqual(fingerprint(), DATA)
        games = manifest()["games"]
        self.assertEqual(len({g["game"] for g in games}), 12)
        self.assertEqual(len({g["sha256"] for g in games}), 12)
        for split, n in (("train", 7), ("dev", 2), ("test", 3)):
            part = [g for g in games if g["split"] == split]
            self.assertEqual(len(part), n)
            self.assertEqual(sum(g["frames"] for g in part), n*5760)
        with self.assertRaises(ValueError):
            next(clips("train", game="E09"))
        with self.assertRaises(ValueError):
            next(clips("all"))
        with self.assertRaises(ValueError):
            find("../secret")
        with self.assertRaises(ValueError):
            Race.load(find("E01-49"))

    def test_puck_and_blade_are_in_metres(self):
        f = self.clip.frame(48)
        self.assertLess(abs(f.puck.x), 23)
        self.assertEqual(len(f.players), 10)
        self.assertGreater(f.players[self.race.slot].enters, 0)
        self.assertIn(self.clip.hands[self.race.slot], (-1, 1))
        self.assertGreater(boards(0, 0)[0], 22)
        self.assertAlmostEqual(boards(22.5, 0)[0], 0)
        self.assertLess(boards(20, 42)[0], 0)

    def test_future_does_not_affect_race(self):
        censored = replace(self.clip, packed=self.clip.packed[:LAST+1] + [None]*(89-LAST))
        trial = run(self.race, reference())
        self.assertEqual(run(Race.load(censored), reference()), trial)
        self.assertEqual(len(trial.controls), 18)
        self.assertEqual(len(trial.path), 19)
        self.assertAlmostEqual(trial.score.gap, 1.407, delta=.001)

    def test_observation_delay_and_no_control_leak(self):
        r = self.race
        b = r.frames[START].players[r.slot]
        view = r.view(b, START)
        self.assertEqual(set(view), set(FIELDS))
        self.assertEqual(len(view), 160)
        self.assertEqual(view["time"], 0)
        self.assertFalse(any("enter" in k or "exit" in k for k in view))
        # Changing a rival's current body cannot affect the current observation.
        other = 5 if r.slot < 5 else 0
        tick = START
        frame = r.frames[tick]
        players = list(frame.players)
        players[other] = players[other]._replace(x=b.x, z=b.z)
        frames = dict(r.frames)
        frames[tick] = frame._replace(players=tuple(players))
        changed = replace(r, frames=frames)
        self.assertEqual(changed.view(b, tick), view)
        self.assertNotEqual(changed.view(b, tick+3), r.view(b, tick+3))
        self.assertEqual(changed.view(b, tick+3)["pressure"], 0)

    def test_own_decisions_change_future_observations(self):
        other = compile_brain(b'{"format":"phl.skater.v1","name":"Brake","rules":[{"set":{"drive":0,"brake":1,"pitch":-25}}]}')
        a = run(self.race, reference())
        b = run(self.race, other)
        self.assertEqual(a.path[0], b.path[0])
        self.assertNotEqual(a.path[-1], b.path[-1])
        self.assertNotEqual(a.score.gap, b.score.gap)
        self.assertEqual(b, run(self.race, other))

    def test_cli_paired_baseline(self):
        stream = io.StringIO()
        with TemporaryDirectory() as temp, redirect_stdout(stream):
            path = str(Path(temp)/"results.json")
            self.assertEqual(main(["bench", "--json", "-o", path]), 0)
            report = json.loads(stream.getvalue())
            self.assertEqual(report, json.loads(Path(path).read_bytes()))
        board = json.loads(PATH.read_bytes())["entries"][0]["dev"]
        self.assertEqual(report["brain_sha256"], REFERENCE)
        self.assertEqual(report["overall"]["reference"], board["summary"])
        self.assertEqual(len(report["cases"]), 96)
        self.assertEqual(report["overall"]["delta_m"], 0)
        self.assertFalse(report["meets_target"])
        self.assertEqual(report["overall"]["candidate"]["clean"], 77)
        text = shown(report)
        self.assertIn("This is Rush against itself, so every change is zero.", text)
        self.assertIn("Gap at most 0.414428 m, 10% below Rush: not yet\nAs many clean arrivals: yes\n", text)

    def test_bench_checks_the_output_before_scoring(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"dev.json"
            path.write_text("earlier scores")
            for out, text in ((path, "already exists"), (Path(temp)/"new"/"dev.json", "There is no folder")):
                with (patch.object(bench, "evaluate", side_effect=AssertionError("Scored too early")),
                      redirect_stderr(io.StringIO()) as err):
                    self.assertEqual(main(["bench", "-o", str(out)]), 1)
                self.assertIn(text, err.getvalue())
            # A file that appears during the run is still safe, and the scores are already on screen.
            with (patch("phl_brains.__main__.fresh"), patch.object(bench, "evaluate", return_value={}),
                  patch.object(bench, "display", side_effect=lambda _: print("Scores")),
                  redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err):
                self.assertEqual(main(["bench", "-o", str(path)]), 1)
            self.assertEqual(out.getvalue(), "Scores\n")
            self.assertIn("dev.json already exists. Choose another name.", err.getvalue())
            self.assertEqual(path.read_text(), "earlier scores")
            # Piping the scores into head closes the screen early. The report is saved anyway.
            with (patch.object(bench, "evaluate", return_value={"n": 96, "a": 1}), redirect_stderr(io.StringIO()),
                  patch.object(bench, "display", side_effect=BrokenPipeError)):
                self.assertEqual(main(["bench", "-o", str(path.with_name("new.json"))]), 1)
            self.assertEqual(path.with_name("new.json").read_bytes(), b'{\n  "a": 1,\n  "n": 96\n}\n')

    def test_bench_scores_the_brain_and_games_you_name(self):
        with (TemporaryDirectory() as temp, patch.object(bench, "evaluate", return_value={}) as score,
              patch.object(bench, "display")):
            path = Path(temp)/"mine.json"
            path.write_bytes(starter("outlet"))
            self.assertEqual(main(["bench", str(path), "--split", "train", "--recent", "--dir", temp]), 0)
            score.assert_called_once_with(compile_brain(starter("outlet")), "train", recent=True, directory=Path(temp))

    def test_recent_uses_the_packs_of_its_split(self):
        for split, packs in (("dev", [13]), ("test", [14, 15])):
            with invented(lambda brain: RUSH), patch.object(bench, "races", return_value=[None]) as cut:
                report = evaluate(split=split, recent=True, directory="packs")
            self.assertEqual([c.args for c in cut.call_args_list], [(n, "packs") for n in packs])
            self.assertEqual((report["benchmark"], report["split"]), ("pickup-recent-v1", split))
            self.assertEqual(report["overall"]["candidate"]["n"], len(packs))
            self.assertNotEqual(report["data_sha256"], DATA)
        with self.assertRaisesRegex(ValueError, "only dev and test"):
            evaluate(split="train", recent=True)

    def test_every_target_has_a_sharp_edge(self):
        """Made-up scores just inside and just outside each limit."""
        edge = compile_brain(starter("edge"))

        def checks(**change):
            with invented(lambda brain: replace(RUSH, **change) if brain is edge else RUSH):
                return evaluate(edge)

        won = checks(gap=.45, body_error=.45)
        self.assertEqual(won["checks"], dict(ten_percent=True, clean=True, blocked=True, route=True))
        self.assertTrue(won["meets_target"])
        self.assertEqual(won["overall"]["delta_m"], -.05)
        for name, change in (("ten_percent", dict(gap=.450002)), ("clean", dict(gap=.45, clean=False)),
                             ("blocked", dict(gap=.45, net=True)), ("route", dict(gap=.45, body_error=.450002))):
            report = checks(**change)
            self.assertEqual([k for k, ok in report["checks"].items() if not ok], [name])
            self.assertFalse(report["meets_target"])

    def test_viewer_offline(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = str(Path(temp)/"test.html")
            self.assertEqual(main(["watch", self.clip.id, "-o", path]), 0)
            self.assertEqual(main(["watch", self.clip.id, "-o", path]), 1)
            self.assertEqual([p.name for p in Path(temp).iterdir()], ["test.html"])
            data = Path(path).read_text("utf-8")
            self.assertIn("E09-46", data)
            self.assertNotIn("__PHL_DATA__", data)
            self.assertNotIn("https://", data)
            self.assertNotIn("http://", data)
        with self.assertRaises(ValueError):
            render("E02-49", reference())
        # Edge loses this race, so swapped names or scores would show.
        page = render("E09-15", compile_brain(starter("edge"))).decode()
        trials = json.loads(page.split('id="data">')[1].split("</script>")[0])["trials"]
        self.assertEqual([(t["name"], t["score"]["clean"]) for t in trials], [("Rush", True), ("Edge", False)])
        self.assertEqual(render(" e09-46"), render("E09-46"))
        with patch("phl_brains.challenge.viewer.find_race", side_effect=ValueError("recent")) as recent:
            with self.assertRaisesRegex(ValueError, "recent"):
                render("g121-001", None, "packs")
            recent.assert_called_once_with("G121-001", "packs")

    def test_watch_never_stops_at_an_earlier_page(self):
        home = os.getcwd()
        with (TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as out,
              patch("phl_brains.challenge.viewer.render", return_value=b"page") as drawn):
            brain = Path(temp)/"try7.json"
            brain.write_text('{"format":"phl.skater.v1","name":"Soft Hands","rules":[]}')
            os.chdir(temp)
            try:
                for command in (["watch"], ["watch", "e09-46"], *[["watch", "E08-12", "try7.json", "--dir", "packs"]]*3):
                    self.assertEqual(main(command), 0)
            finally:
                os.chdir(home)
            names = ["E09-46", "E09-46-2", "E08-12-soft-hands", "E08-12-soft-hands-2", "E08-12-soft-hands-3"]
            self.assertEqual(out.getvalue(), "".join(f"Saved {name}.brain.html\n" for name in names))
            self.assertEqual(len(list(Path(temp).glob("*.brain.html"))), 5)
            drawn.assert_called_with("E08-12", load(brain), Path("packs"))

    def test_race_from_both_sides(self):
        seen = set()
        for c in clips("dev", game="E09"):
            if c.team in seen:
                continue
            seen.add(c.team)
            r = Race.load(c)
            body = r.frames[START].players[r.slot]
            view = r.view(body, START)
            self.assertEqual(view["x"], c.team*body.x)
            self.assertEqual(view["hand"], c.hands[c.focus])
            self.assertAlmostEqual(view["puck.distance"],
                                   (view["puck.right"]**2 + view["puck.ahead"]**2)**.5,
                                   delta=.025)
            self.assertEqual(len(run(r, reference()).controls), 18)
            if len(seen) == 2:
                break
        self.assertEqual(seen, {-1, 1})


class Challengers(unittest.TestCase):
    """Rush against itself hides mistakes in a paired score. Real challengers do not."""
    @classmethod
    def setUpClass(cls):
        cls.board = {row["name"]: row for row in json.loads(PATH.read_bytes())["entries"]}
        cls.bots = scoreboard.entries()
        cls.reports = {bot.name: evaluate(bot, "dev") for bot in cls.bots}

    def test_published_development_rows(self):
        self.assertEqual([*self.reports], ["Rush", "Edge", "Outlet", "Race Line"])
        for name, report in self.reports.items():
            with self.subTest(name):
                pair, row = report["overall"], self.board[name]["dev"]
                self.assertEqual(report["brain_sha256"], self.board[name]["sha256"])
                self.assertEqual(pair["reference"], self.board["Rush"]["dev"]["summary"])
                self.assertEqual(pair["candidate"], row["summary"])
                self.assertEqual((pair["gained"], pair["lost"]), (row["gained"], row["lost"]))
                for part in ("games", "slices"):
                    self.assertEqual({k: v["candidate"] for k, v in report[part].items()}, row[part])
        with (patch.object(scoreboard, "entries", return_value=self.bots),
              patch.object(scoreboard, "evaluate", lambda bot, split: self.reports[bot.name]),
              redirect_stdout(io.StringIO()) as out):
            scoreboard.main([])
        self.assertIn("Race Line       dev    0.488300 m    69/96 clean", out.getvalue())
        self.assertIn("Published development rows reproduced.", out.getvalue())

    def test_change_and_checks(self):
        for name, delta in (("Edge", .008518), ("Outlet", .015822), ("Race Line", .027824)):
            self.assertEqual(self.reports[name]["overall"]["delta_m"], delta)
        self.assertEqual(self.reports["Race Line"]["checks"],
                         dict(ten_percent=False, clean=False, blocked=False, route=True))
        # Standing on the brake misses every target.
        stop = evaluate(compile_brain('{"format":"phl.skater.v1","name":"Brake","rules":'
                                      '[{"set":{"drive":0,"brake":1,"pitch":-25}}]}'))
        pair = stop["overall"]
        self.assertEqual((pair["delta_m"], pair["gained"], pair["lost"]), (2.209943, 0, 77))
        self.assertEqual(set(stop["checks"].values()), {False})

    def test_display_says_what_to_watch(self):
        text = shown(self.reports["Race Line"])
        self.assertNotIn("against itself", text)
        self.assertIn("Clean arrivals gained: 3. Watch E08-12, E09-25, E09-21\n"
                      "Clean arrivals lost: 11. Watch E09-34, E09-24, E08-06, E09-30, E08-09\n"
                      "Gap at most 0.414428 m, 10% below Rush: not yet\nAs many clean arrivals: not yet\n"
                      "As few blocked races: not yet\nBody error at most 0.05 m worse: yes\n", text)
        self.assertIn("As many clean arrivals: not yet\nAs few blocked races: yes\n", shown(self.reports["Edge"]))

    def test_training_refuses_other_packs(self):
        with patch.object(train_pickup, "clips", return_value=()):
            for pack in (13, 14):
                with self.assertRaisesRegex(ValueError, "only training packs"):
                    list(train_pickup.training_set([pack]))


class Scoreboard(unittest.TestCase):
    """Made-up scores. This never loads or runs the public test games."""
    def play(self, *flags, recipe="as published", changed=None):
        scored = []

        def score(bot, split):
            scored.append((bot.name, split))
            pair = dict(candidate=dict(gap_m=.5, clean=1, n=2, blocked=0, route_m=.4), gained=0, lost=1)
            return dict(overall=pair, games={"E00": pair}, slices={"fast": pair})

        def bot(digest):
            return SimpleNamespace(name="Race Line", digest=digest)

        with (TemporaryDirectory() as temp, patch.object(scoreboard, "evaluate", score),
              patch.object(scoreboard, "build", return_value=bot(recipe)),
              patch.object(scoreboard, "PATH", Path(temp)/"scores.json"), redirect_stdout(io.StringIO()) as out):
            published = scoreboard.board([*scoreboard.entries()[:3], bot("as published")], ("dev", "test"))
            if changed:
                published["entries"][1][changed]["lost"] = 2
            scoreboard.PATH.write_text(json.dumps(published))
            scored.clear()
            try:
                scoreboard.main([*flags])
            except SystemExit as end:
                print(end)
        return out.getvalue(), scored

    def test_test_rows_need_the_flag(self):
        names = ["Rush", "Edge", "Outlet", "Race Line"]
        text, scored = self.play()
        self.assertEqual(scored, [(name, "dev") for name in names])
        self.assertIn("Published development rows reproduced. Test rows were not run.", text)
        text, scored = self.play("--test")
        self.assertEqual(scored, [(name, split) for name in names for split in ("dev", "test")])
        self.assertTrue(text.endswith("All published numbers reproduced.\n"))
        text, scored = self.play("--json")
        self.assertEqual(len(scored), 4)
        self.assertEqual({"name", "sha256", "dev"}, set(json.loads(text)["entries"][3]))

    def test_an_edited_recipe_stops_before_scoring(self):
        for flags in ([], ["--test"]):
            text, scored = self.play(*flags, recipe="edited")
            self.assertEqual(scored, [])
            self.assertIn("Race Line is not the published brain. Run this on clean main", text)
        text, scored = self.play("--json", recipe="edited")
        self.assertEqual(json.loads(text)["entries"][3]["sha256"], "edited")

    def test_a_changed_score_names_its_row(self):
        for flags, split in (([], "dev"), (["--test"], "test")):
            self.assertIn("published board (Edge).", self.play(*flags, changed=split)[0])
        self.assertIn("rows reproduced", self.play(changed="test")[0])
