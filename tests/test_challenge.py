"""Keep the small challenge reproducible without credentials or a renderer."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phl_brains import FIELDS, compile_brain
from phl_brains.__main__ import main
from phl_brains.challenge.bench import DATA, REFERENCE, reference
from phl_brains.challenge.data import find, manifest, clips, fingerprint, START, LAST
from phl_brains.challenge.motion import boards
from phl_brains.challenge.race import Race, run
from phl_brains.challenge.viewer import render
from examples.scoreboard import PATH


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

    def test_viewer_offline(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = str(Path(temp)/"test.html")
            self.assertEqual(main(["watch", self.clip.id, "-o", path]), 0)
            self.assertEqual(main(["watch", self.clip.id, "-o", path]), 1)
            data = Path(path).read_text("utf-8")
            self.assertIn("E09-46", data)
            self.assertNotIn("__PHL_DATA__", data)
            self.assertNotIn("https://", data)
            self.assertNotIn("http://", data)
        with self.assertRaises(ValueError):
            render("E02-49", reference())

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
