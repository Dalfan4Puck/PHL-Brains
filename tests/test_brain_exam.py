import json
import tempfile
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
                            minutes=60, memory_gb=8, found=dict(card="a card"))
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

    def test_there_is_a_package_even_when_every_part_has_failed(self):
        from research.brain import tonight
        a = SimpleNamespace(folder=self.folder, shown="local/tonight", smoke=False, no_game=False)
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
