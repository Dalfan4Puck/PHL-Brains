import io
import json
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


@unittest.skipUnless(np, "NumPy or PyTorch is not installed")
class ExamTest(unittest.TestCase):
    """The exam of the one brain, and the one line that teaches it and lets it play."""

    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = Path(held.name).resolve()

    def test_a_jam_is_a_key_held_for_a_second_without_getting_faster_than_a_walk(self):
        from research.brain.exam import jams
        keys, speed = np.zeros((90, 3, 2)), np.zeros((90, 3))
        keys[10:40, 0, 1] = 1                       # just long enough
        keys[10:39, 1, 0] = -1                      # one decision too short
        keys[10:69, 2, 1], speed[39, 2] = 1, 1.2    # in the middle he gets going
        self.assertEqual(jams(keys, speed).tolist(), [30, 0, 0])
        keys[10:40, 0, 1] = np.tile([1, -1], 15)    # another key does not save him
        self.assertEqual(jams(keys, speed)[0], 30)

    def test_the_uneven_line_ups_come_first(self):
        from research.brain.exam import plan
        shifts = plan()
        self.assertEqual((len(shifts), len(set(shifts))), (56, 56))
        self.assertEqual({name for name, _, _ in shifts[:24]}, {"4v1", "3v1"})
        self.assertEqual(sum(side for _, _, side in shifts), 28)

    def test_the_same_call_goes_on_and_another_brain_plays_again(self):
        from research.brain import exam, net
        shifts, said = [("4v1", "D01", 0), ("2v2", "D01", 1)], []
        say = lambda text, **_: said.append(text)
        self.assertEqual(exam.play(self.folder / "exam", None, shifts[:1], seconds=1, game=False, say=say), 1)
        self.assertEqual(exam.play(self.folder / "exam", None, shifts, seconds=1, game=False, say=say), 2)
        self.assertEqual(len(said), 2)              # the first shift was not played twice
        net.save(net.Brain(**net.SHAPES["small"]), self.folder / "brain.npz")
        self.assertEqual(exam.play(self.folder / "exam", self.folder / "brain.npz", shifts, seconds=1, game=False, say=say), 2)
        rows = exam.marks(self.folder / "exam")
        self.assertEqual({r["brain"] for r in rows}, {exam.sha(self.folder / "brain.npz")})
        self.assertEqual([r["frames"] for r in rows], [30, 30])
        base = json.loads((exam.HERE / "zero.json").read_text(encoding="utf-8"))
        table = exam.lines(rows, base)
        self.assertEqual([line.split("  ")[0] for line in table], ["place", "4v1 as 4", "2v2"])
        self.assertTrue(all(line.isascii() for line in table))

    def test_the_house_player_has_a_row_for_every_place(self):
        from research.brain import exam
        base = json.loads((exam.HERE / "zero.json").read_text(encoding="utf-8"))
        here = {(z["lineup"], z["start"], z["side"]) for z in base}
        self.assertLessEqual(set(exam.plan()), here)

    def test_no_name_of_the_machine_gets_out(self):
        from research.brain.tonight import clean
        names = [("C:\\Users\\Jo Doe\\repo", "REPO"), ("Jo Doe", "SOMEBODY")]
        for text, wanted in (('File "C:\\Users\\Jo Doe\\repo\\a.py", line 3', 'File "REPO\\a.py", line 3'),
                             ("c:\\users\\jo doe\\repo", "REPO"), ("Jo Doery and Jo Doe", "Jo Doery and SOMEBODY"),
                             ("in D:\\Steam Library\\common\\Puck\\x.dll now", "in PLACE now"), ('{"at": "D:\\\\My Games\\\\Puck"}', '{"at": "PLACE"}'),
                             ("E:/games/puck", "PLACE"), ("at 23:15 https://github.com/a/b", "at 23:15 https://github.com/a/b")):
            self.assertEqual(clean(text, names), wanted)

    def test_a_card_that_cannot_learn_never_becomes_a_processor(self):
        from research.brain import tonight
        a = SimpleNamespace(folder=self.folder, shown="local/tonight", lessons_shown="local/lessons", smoke=False, allow_cpu=False, no_game=False,
                            minutes=60, memory_gb=8, found=dict(card="a card"), way="odd")
        calls = []

        def run(a, name, argv, minutes):
            calls.append((name, [str(x) for x in argv]))
            if name == "1-check":
                tonight.write(a.folder / "found-check.json", dict(torch="2.11.0", card="a card", card_free_gb=11))
            elif name == "5-count":
                tonight.write(a.folder / "found-lessons.json", dict(games=95, bots=50))
            else:
                (a.folder / "logs").mkdir(exist_ok=True)
                (a.folder / "logs" / f"{name}.txt").write_text("Traceback\nValueError: no number\n", encoding="utf-8")
                return "exit code 1: ValueError: no number"
            return ""

        with mock.patch.object(tonight, "run", run), mock.patch.object(tonight, "lonely", lambda a: False), mock.patch.object(tonight.sys, "version_info", (3, 13)):
            with self.assertRaisesRegex(tonight.Halt, "do not work on a card.*Traceback . ValueError: no number"):
                tonight.check(a)
            self.assertEqual(tonight.learn(a)["state"], "failed")
        tried = [argv[argv.index("--device"):] for name, argv in calls if name in ("1-smoke", "5-learn")]
        self.assertEqual(tried, [["--device", "cuda"]] * 5)

    def test_the_bar_is_link_where_a_man_is_alone_and_else_the_house_player(self):
        from phl_brains.ctu import openings
        from research import teamplay
        from research.brain import bar, exam
        from research.teamplay import play
        shifts = bar.plan()
        self.assertEqual((len(shifts), len(set(shifts))), (48, 48))
        self.assertLessEqual({s for s in exam.plan() if s[0] in bar.LINEUPS}, set(shifts))      # every such shift of the exam has its bar
        self.assertEqual({(name, side) for name, _, side in shifts[:30]}, {("4v1", 1), ("3v1", 1), ("2v1", 1), ("1v1", 0), ("1v1", 1)})
        old, seen = teamplay.Shift, []

        def game(where, opening, seconds, red, blue):
            seen.append((red and red.name, blue and blue.name, play.Shift is bar.Solo, teamplay.Shift is bar.Solo))

        with mock.patch.object(play, "leg", game):
            for name, side in ("4v1", 1), ("4v1", 0), ("1v1", 0), ("1v1", 1):
                bar.leg(self.folder, openings.schedule(["D01"], exam.mode(name))[0], side, 1)
        self.assertEqual([s[:2] for s in seen], [(None, "Link"), (None, None), ("Link", None), (None, "Link")])
        self.assertTrue(all(s[2] and s[3] for s in seen))
        self.assertTrue(teamplay.Shift is old and play.Shift is old)

    def test_the_way_to_play_stands_in_every_mark_and_two_ways_never_mix(self):
        from research.brain import exam
        asked, shifts, quiet = [], [("4v1", "D01", 1), ("1v1", "D02", 0)], lambda *a, **k: None

        def factory(brain, **options):
            return lambda: asked.append(options) or "line"

        def game(where, opening, seconds, red, blue):
            where.mkdir()
            np.savez(where / "tape.npz", b=np.zeros((31, 10, 19), "f"), commands=np.zeros((30, 10, 12), "f"))
            team = {k: 0 for k in exam.TOTALS}
            return dict(teams=[team, team], roles=opening.roles.tolist(), goal=0, frames=30)

        with mock.patch("research.brain.player.factory", factory), mock.patch.object(exam, "rehearsal", game):
            for _ in range(2):
                exam.play(self.folder, None, shifts, game=False, say=quiet)
            self.assertEqual(asked, [dict(hide=True), dict(hide=False)])            # D01 hidden, D02 not, and nothing twice
            for name in "4v1-D01-blue.json", "1v1-D02-red.json":                    # run 1 wrote no way at all
                old = exam.read(self.folder / name)
                self.assertEqual(old.pop("way"), dict(name="odd"))
                exam.write(self.folder / name, old)
            exam.play(self.folder, None, shifts, game=False, say=quiet)
            with self.assertRaisesRegex(SystemExit, "folder of its own"):
                exam.play(self.folder, None, shifts, game=False, say=quiet, way="calm")
            self.assertEqual(len(asked), 2)
            calm = dict(hide=True, heat=[.3, .5, .5, .5])
            for _ in range(2):
                exam.play(self.folder / "calm", None, shifts, game=False, say=quiet, way="calm")
            self.assertEqual(asked[2:], [calm, calm])
            self.assertEqual([(r["way"], r["hide"]) for r in exam.marks(self.folder / "calm")], [(dict(name="calm", **calm), True)] * 2)
            exam.play(self.folder / "other", None, shifts, game=False, say=quiet, way=dict(heat=(0, 1, 1, 1)))
            self.assertEqual(asked[4:], [dict(hide=True, heat=[0, 1, 1, 1]), dict(hide=False, heat=[0, 1, 1, 1])])
            both = [*exam.marks(self.folder), *exam.marks(self.folder / "calm")]
            self.assertIn("MIXED", next(exam.told(both)))
            self.assertIn("against Gather (1v1) or a line with Cradle Lines", next(exam.told(both[:2])))

    def test_the_line_of_run_1_takes_a_way_and_goes_on_in_a_folder_that_has_begun_without_one(self):
        from research.brain import exam, tonight
        self.assertEqual(set(exam.WAYS), {"odd", "calm", "blind", "read"})
        asked = []

        def factory(brain, **options):
            return lambda: asked.append(options) or "line"

        def game(where, opening, seconds, red, blue):
            where.mkdir()
            np.savez(where / "tape.npz", b=np.zeros((31, 10, 19), "f"), commands=np.zeros((30, 10, 12), "f"))
            team = {k: 0 for k in exam.TOTALS}
            return dict(teams=[team, team], roles=opening.roles.tolist(), goal=0, frames=30, callMsMedianP95Max=[1, 2, 3])

        def line(folder, way):
            a = SimpleNamespace(folder=folder, shown="local/tonight-small", smoke=True, no_game=True, way=way, memory_gb=8)
            self.assertEqual(tonight.me(a, "exam")[-4:], ["--way", way, "--smoke", "--no-game"])
            folder.mkdir(exist_ok=True)
            tonight.find_exam(a)
            found = tonight.read(folder / "found-exam.json")
            tonight.write(folder / "6-exam.json", dict(found, state="done", trouble=[]))
            return found, "\n".join(tonight.summary(a, []))

        with mock.patch("research.brain.player.factory", factory), mock.patch.object(exam, "rehearsal", game), mock.patch("builtins.print"):
            found, text = line(self.folder / "new", "calm")
            self.assertEqual((asked, found["way"]["name"]), ([dict(hide=True, heat=[.3, .5, .5, .5])] * 3, "calm"))
            self.assertIn("way to play: calm, it never sees its last order, dice 0.3 0.5 0.5 0.5\n", text)
            self.assertIn("forecast for the way odd: goals", text)
            found, text = line(self.folder / "old", "odd")
            self.assertNotIn("way to play", text)
            self.assertIn("forecast: goals", text)
            asked.clear()
            for mark in (self.folder / "old" / "exam").glob("*.json"):              # as 75c5da3 has left it, with one shift to play
                row = exam.read(mark)
                row.pop("way")
                exam.write(mark, row)
            mark.unlink()
            found, text = line(self.folder / "old", "calm")
            self.assertEqual((asked, found["way"], found["asked"], found["played"]), ([dict(hide=True)], dict(name="odd"), "calm", 3))
            self.assertIn("way to play: odd, half of the starts hide its last order, dice as learned. calm was asked for, but this exam had begun like that\n", text)
            self.assertIn("forecast: goals", text)

    def test_the_exam_ends_when_the_loop_that_started_it_is_gone(self):
        import os
        from threading import Event
        from research.brain import exam
        clock, quiet = self.folder / "clock.json", lambda *a, **k: None
        ways = dict(gone=True, still=False, none=False, lives=False)
        for name, ends in ways.items():
            gone = Event()
            if name == "none":
                clock.unlink()
            else:
                clock.write_text("{}", encoding="utf-8")
                os.utime(clock, (1, 1) if name == "still" else None)                # still: an old file, and nobody writes it any more
            exam.watch(clock, quiet, every=.01, old=.3, end=gone.set)
            if name in ("gone", "lives"):
                for k in range(4 if name == "gone" else 60):
                    time.sleep(.02)
                    os.utime(clock)
            self.assertEqual(gone.wait(2 if ends else .3 if name != "lives" else .01), ends, name)

    def test_every_lone_man_of_the_bar_sits_where_link_is_put(self):
        from phl_brains.ctu import openings, skater
        from research.brain import bar, exam
        for name, start, side in bar.plan():
            men = [int(k) for k in np.flatnonzero(openings.schedule([start], exam.mode(name))[0].roles[5 * side:5 * side + 4] > 0)]
            self.assertEqual(len(men) == 1, name == "1v1" or side == 1, (name, start, side))
            if len(men) == 1:
                self.assertEqual(5 * side + men[0], skater.SLOTS[side], (name, start, side))

    def test_a_second_bar_half_files_and_the_exam_of_a_brain_in_the_same_folder(self):
        from research.brain import bar, exam, tonight
        shifts, played = [("4v1", "D01", 1), ("1v1", "D01", 0)], []

        def leg(where, opening, side, seconds, game):
            with self.assertRaises(SystemExit):         # while this one plays
                bar.play(self.folder, shifts, seconds=1, say=lambda *a, **k: None)
            where.mkdir()
            np.savez(where / "tape.npz", b=np.zeros((31, 10, 19), "f"), commands=np.zeros((30, 10, 12), "f"))
            played.append(where.name)
            team = {k: 0 for k in exam.TOTALS}
            return dict(teams=[team, team], roles=opening.roles.tolist(), goal=0, frames=30)

        quiet = lambda *a, **k: None
        with mock.patch.object(bar, "leg", leg), mock.patch.object(bar, "code", lambda: "rule-0-new"):
            self.assertEqual(bar.play(self.folder, shifts, seconds=1, say=quiet), 2)
            self.assertEqual(bar.play(self.folder, shifts, seconds=1, say=quiet), 2)
            self.assertEqual(played, ["4v1-D01-blue-1", "1v1-D01-red-1"])                                   # nothing twice
            (self.folder / "4v1-D01-blue.json").write_text('{"format": ', encoding="utf-8")                 # the plug was pulled
            (self.folder / "1v1-D01-red-1" / "tape.npz").unlink()
            self.assertEqual(bar.play(self.folder, shifts, seconds=1, say=quiet), 2)
            self.assertEqual(sorted(played[2:]), ["1v1-D01-red-2", "4v1-D01-blue-2"])
            told = bar.lines(self.folder)
            self.assertIn("2 of 48", told[0])
            self.assertEqual([line.split() for line in told[2:]], [["4v1", "as", "1", "1", "0-0", "0-0", "0-0", "0.0", "|", "-"], ["1v1", "1", "0-0", "0-0", "0-0", "0.0", "|", "-"]])
            old = exam.read(self.folder / "1v1-D01-red.json")
            tonight.write(self.folder / "1v1-D01-red.json", dict(old, brain="rule-0-old"))                  # an older Link does not count
            self.assertIn("1 of 48", bar.lines(self.folder)[0])
            tonight.write(self.folder / "1v1-D01-red.json", dict(old, brain="0123456789"))
            with self.assertRaisesRegex(SystemExit, "folder of its own"):
                bar.play(self.folder, shifts, seconds=1, say=quiet)
        self.assertEqual(bar.lines(self.folder / "nothing"), [])

    def test_solo_leaves_everything_to_the_house_player_but_the_seat_of_link(self):
        from phl_brains.ctu import openings
        from research.brain import bar
        opening = openings.schedule(["D01"], "4v1-g")[0]
        given = np.random.default_rng(0).uniform(-1, 1, (10, 12)).astype("f")
        for blue in None, bar.link():
            hook = bar.Solo(opening, 3, None, blue)
            self.assertEqual(np.flatnonzero(hook.mask).tolist(), [5] if blue else [])
            frame = SimpleNamespace(f=opening.f[-1].copy(), b=opening.b[-1].copy())
            frame.f[0] = 0
            orders, wrists = hook.step(frame, given, {})
            same = (orders == given).all(1)
            self.assertEqual(same.tolist(), [True] * 5 + [blue is None] + [True] * 4)
            self.assertEqual((hook.n, wrists), (1, {}))

    def test_nobody_is_named_in_the_package_also_when_an_error_names_a_folder(self):
        from research.brain import tonight
        home = "C:\\Users\\Jörg O'Brien"
        names = [(home.replace("\\", "\\\\"), "HOME"), (home, "HOME"), ("Jörg O'Brien", "SOMEBODY"), ("DESKTOP-7QK", "SOMEBODY")]
        place = home.replace("Users", "Leute") + "\\Kunde Meier\\tape.npz"
        error = str(FileNotFoundError(2, "No such file or directory", place))
        a = SimpleNamespace(folder=self.folder, shown="local/tonight", smoke=True, no_game=True, until=time.monotonic() + 3000, way="odd")
        with mock.patch.object(tonight, "secrets", lambda: names):
            trouble = tonight.run(a, "6-exam", ["json.tool", place], 1)
            self.assertIn("PLACE", trouble)
            said = [trouble, error, error[:-9], f"on DESKTOP-7QK {place}"]
            tonight.write(self.folder / "6-exam.json", tonight.scrub(dict(state="failed", trouble=said), names))
            tonight.write(self.folder / "5-learn.json", dict(state="failed", trouble=said, said=[error]))        # written by an older version
            shift = self.folder / "exam" / "4v1-D01-red-1"
            shift.mkdir(parents=True)
            tonight.write(shift / "score.json", dict(goal=0, note=error))
            tonight.write(self.folder / "exam" / "4v1-D01-red.json", {"folder": shift.name, "note": said, place: r"C:\Users\JANEDO~1\AppData\Local\Temp"})
            tonight.find_pack(a)
        inside = {}
        for name in "tonight-1.zip", "tonight-1-tapes.zip":
            with zipfile.ZipFile(self.folder / name) as z:
                inside |= {f"{name} {n}": z.read(n).decode("utf-8") for n in z.namelist()}
        both = ["exam/4v1-D01-red.json", "exam/4v1-D01-red-1/score.json"]
        self.assertEqual(set(inside), {f"tonight-1.zip {n}" for n in ("5-learn.json", "6-exam.json", "SUMMARY.md", "logs/6-exam.txt", *both)} | {f"tonight-1-tapes.zip {n}" for n in both})
        for name, text in [*inside.items(), ("SUMMARY.md outside", (self.folder / "SUMMARY.md").read_text(encoding="utf-8"))]:
            for word in "J\u00f6rg", "J\\u00f6rg", "Brien", "Leute", "Kunde", "Meier", "7QK", "JANEDO":
                self.assertNotIn(word, text, name)
            if name.endswith(".json"):
                json.loads(text)
        self.assertEqual(json.loads(inside["tonight-1.zip 5-learn.json"])["state"], "failed")

    def test_a_small_run_has_a_folder_of_its_own(self):
        from research.brain import tonight
        seen = []

        def lock(folder):
            seen.append(folder.relative_to(self.folder).as_posix())
            raise SystemExit

        for argv in [], ["--smoke"], ["--no-game"], ["--folder", "local/x"]:
            with mock.patch.object(tonight, "ROOT", self.folder), mock.patch.object(tonight, "lock", lock), mock.patch("sys.argv", ["tonight", *argv]), \
                    mock.patch("sys.stdout", io.TextIOWrapper(io.BytesIO())), mock.patch("sys.stderr", io.TextIOWrapper(io.BytesIO())), self.assertRaises(SystemExit):
                tonight.main()
        self.assertEqual(seen, ["local/tonight", "local/tonight-small", "local/tonight-small", "local/x"])

    def test_what_is_there_after_a_stop_counts(self):
        from research.brain import tonight
        a = SimpleNamespace(folder=self.folder, shown="local/tonight", lessons_shown="local/lessons", memory_gb=8, minutes=60, smoke=False, no_game=False, found={}, way="odd")
        (self.folder / "exam").mkdir()
        tonight.write(self.folder / "found-exam.json", dict(brain="new", of=56, played=0))
        for k, brain in enumerate(("new", "new", "old")):
            tonight.write(self.folder / "exam" / f"4v1-D0{k + 1}-red.json", dict(brain=brain))
        with mock.patch.object(tonight, "run", lambda *_: "exit code 1: killed"):
            out = tonight.exam(a)
        self.assertEqual((out["state"], out["played"], out["of"]), ("partly", 2, 56))
        calls = []

        def run(a, name, argv, minutes):
            calls.append(name)
            tonight.write(self.folder / "found-lessons.json", dict(games=95, bots=50))
            return "stopped at its limit of 80 minutes" if name == "5-learn" else ""

        with mock.patch.object(tonight, "run", run), mock.patch.object(tonight, "newest", lambda a: "a brain"):
            self.assertEqual(tonight.learn(a)["state"], "partly")
        self.assertEqual(calls, ["5-count", "5-learn"])

    def test_seconds_a_minute_are_over_the_minutes_of_the_one_who_played_them(self):
        from research.brain import exam

        def row(frames, jam):
            none = dict.fromkeys(exam.TOTALS, 0)
            return dict(lineup="2v2", start="D01", side=0, frames=frames, same=.5, mine=none | dict(jam=jam), theirs=none | dict(jam=0))
        self.assertIn("6.0 (3.0)", exam.lines([row(300, 2)], [row(900, 3)])[1])      # 2 s in ten seconds for two men, and 3 s in thirty

    def test_there_is_a_package_even_when_every_part_has_failed(self):
        from research.brain import tonight
        a = SimpleNamespace(folder=self.folder, shown="local/tonight", smoke=False, no_game=False, way="odd")
        (self.folder / "logs").mkdir()
        (self.folder / "logs" / "2-setup.txt").write_text("the folders of the game", encoding="utf-8")
        (self.folder / "logs" / "4-lessons.txt").write_text("nothing came", encoding="utf-8")
        tonight.write(self.folder / "4-lessons.json", dict(state="failed", games=0, minutes=1, trouble=["no\nnet"]))
        tonight.find_pack(a)
        with zipfile.ZipFile(self.folder / "tonight-1.zip") as z:
            self.assertEqual(sorted(z.namelist()), ["4-lessons.json", "SUMMARY.md", "logs/4-lessons.txt"])
        shift = self.folder / "exam" / "4v1-D01-red-1"      # then a power cut leaves a broken tape and an empty result
        shift.mkdir(parents=True)
        (shift / "tape.npz").write_bytes(b"half a tape")
        (self.folder / "exam" / "4v1-D01-blue.json").write_bytes(b"")
        (self.folder / "exam" / "4v1-D01-red.json").write_text('{"format": "phl.brain.exam.v1", "folder": "4v1-D01-red-1"}', encoding="utf-8")
        tonight.find_pack(a)
        with zipfile.ZipFile(self.folder / "tonight-1.zip") as z:
            self.assertIn("exam/4v1-D01-red.json", z.namelist())
        self.assertIn("SUMMARY send back", (self.folder / "SUMMARY.md").read_text(encoding="utf-8"))
        told = (self.folder / "SUMMARY.md").read_text(encoding="utf-8").splitlines()
        self.assertTrue(all(line.startswith("SUMMARY ") for line in told))
        self.assertTrue(any("WENT WRONG in lessons: no net" in line for line in told))
        self.assertLessEqual(len(told), 40)


if __name__ == "__main__":
    unittest.main()
