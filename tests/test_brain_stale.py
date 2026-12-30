"""Tests for loop 4: old words of the house player that are no lesson any more (stale.py), Link's word at a loose puck, and the shooter that goes with every brain."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "PyTorch is not installed")
class OldWords(unittest.TestCase):
    """A shift of the house player that lies in the checkout."""

    @classmethod
    def setUpClass(cls):
        from phl_brains.ctu import openings
        from research.brain import house
        _, get = house.bundled(121)
        cls.play, cls.tape = openings.schedule(["D01"], "5v5")[0], dict(get())
        cls.orders, cls.busy = cls.tape["commands"].copy(), np.zeros(cls.tape["commands"].shape[:2], "i1")
        cls.sheet = house.sheet(cls.tape, cls.play, cls.orders, cls.busy, 0, 900)
        s = cls.sheet
        cls.seen = [s["puck"], *(np.concatenate([s[f"{k}_past"], s[k]]) for k in ("body", "flag")), s["roles"]]

    def test_the_moments_are_those_of_the_better_teacher(self):
        """level.better() saw the pictures before the start too, and it lets a shot end. Everything else is the same rule."""
        from research.brain import house, level, stale
        _, _, where = level.better(self.tape, self.play, self.orders, self.busy, 900)
        old, new = stale.loose(*self.seen, self.sheet["busy"]), where[:, house.SEATS]
        self.assertGreater(new.sum(), 100)
        self.assertGreater((old & new).sum() / (old | new).sum(), .9)

    def test_how_long_links_word_lasts(self):
        """Nobody has the puck until our nearest man has it from decision 30 on. Link speaks until he has had it for so many decisions."""
        from research.brain import stale
        T, roles = 90, np.array([1, 1, 0, 0, 3, 1, 1, 0, 0, 3])
        puck, body, flag = np.zeros((T, 6)), np.zeros((T + 3, 10, 13)), np.zeros((T + 3, 10, 7))
        body[..., 0] = body[..., 7] = 3 * np.arange(10) + 8
        body[..., 0, 0] = 1
        body[33:, 0, 7:10] = [0, 0, .1]
        for has in (9, 30):
            out = stale.loose(puck, body, flag, roles, None, has)
            self.assertEqual((np.flatnonzero(out[:, 0, 0])[[0, -1]].tolist(), out[:, 0, 1:].any()), ([0, 30 + has - 2], False))

    def test_a_whole_shift_at_once_sees_what_the_eyes_see(self):
        from research.brain import level, stale
        puck, body, flag, roles = (np.asarray(q, float) for q in self.seen)
        for side in (0, 1):
            film, eyes = stale.Film(side, roles, puck, body, flag), level.Eyes(side, roles)
            eyes.free = level.LOOSE
            for t in range(len(puck)):
                a, b = film.look(), eyes.look(puck[t], body[t + 3], flag[t + 3], body[t], flag[t])
                self.assertEqual((a.last, a.had, a.free, a.kept, a.nearest(), a.loose()), (b.last, b.had, b.free, b.kept, b.nearest(), b.loose()), t)
                np.testing.assert_allclose(a.reach, b.reach)
                np.testing.assert_array_equal(a.down, b.down)

    def test_a_free_road_is_out_from_its_first_moment(self):
        """Red's first skater carries the puck up the middle, nobody else is there. After thirty decisions somebody stands in his way."""
        from research.brain import stale
        T, roles = 60, np.array([1, 0, 0, 0, 3, 1, 0, 0, 0, 3])
        puck, body, flag = np.zeros((T, 6)), np.zeros((T + 3, 10, 13)), np.zeros((T + 3, 10, 7))
        puck[:, 2] = np.linspace(5, 15, T)
        body[..., 7:10] = body[..., 0:1] = 50
        body[3:, 0, 0], body[3:, 0, 1], body[3:, 0, 7:10] = 0, puck[:, 2] - 1, puck[:, :3] + [0, 0, .1]
        body[33:, 5, 0:2] = [0, 25]                                 # he comes at decision 30
        out = stale.roads(puck, body, flag, roles)
        self.assertEqual((out[:30, 0, 0].all(), out[30:].any(), out[:, 0, 1:].any(), out[:, 1].any()), (True, False, False, False))
        body[13:, 5, 0:2] = [0, 25]                                 # too short for a road
        self.assertFalse(stale.roads(puck, body, flag, roles).any())

    def test_the_shelf_leaves_them_out(self):
        from research.brain import apprentice as a, stale
        after, _ = a.ending(self.sheet, 1)
        gave = np.zeros(self.sheet["mask"].shape, "i1")
        gave[100:160, 0, 1] = 2                                     # the house player went a way to the net in our seat
        ours = np.array([[True] * 4, [False] * 4])
        with tempfile.TemporaryDirectory() as d:
            def shelf(out, lasts=9, **facts):
                a.save(Path(d) / "0001.npz", {**{k: self.sheet[k] for k in (*a.STATE, "busy")}, **after, "gave": gave, "ours": ours, "facts": np.array(json.dumps(dict(start="5v5-G060-1", link=[], **facts)))})
                shelf = a.Shelf(dict(advice=[Path(d)]), out=out, lasts=lasts)
                shelf.look()
                return shelf
            plain, both = shelf(()), shelf(("loose", "roads"))
            new = shelf(("loose",), loose_word="link")
            until = lambda *seen: np.arange(len(seen[0]))[:, None, None] < seen[5] * np.ones((1, 2, 4), int)
            with mock.patch.object(stale, "loose", until):
                longer, same, shorter = (shelf(("loose",), today, loose_word="link", link_lasts=then) for today, then in ((30, 9), (30, 30), (9, 30)))
        first, second, third = (q.parts["advice"][0]["mask"] for q in (plain, both, new))
        gone = stale.loose(*self.seen, self.sheet["busy"]) | stale.roads(*self.seen) | (gave == 2)
        np.testing.assert_array_equal(second, first & ~gone)
        np.testing.assert_array_equal(third, first)                 # Link's words stand there already
        for q in (same, shorter):
            np.testing.assert_array_equal(q.parts["advice"][0]["mask"], first)
        self.assertTrue(first[9:30].any())
        first[9:30] = False                                         # today his word lasts longer than in this file: 30 decisions, not 9
        np.testing.assert_array_equal(longer.parts["advice"][0]["mask"], first)
        self.assertGreater(both.words["loose"], 100)
        self.assertEqual(sum(plain.words[k] for k in ("loose", "roads")), 0)
        T = len(first)
        deeds = [q.batch("deeds", 1, T, mirror=0, only=[0]).mask[100:160, 0, 1].any() for q in (plain, both)]
        self.assertEqual(deeds, [True, False])                      # and they were no deeds of ours


@unittest.skipUnless(torch, "PyTorch is not installed")
class TheRoad(unittest.TestCase):
    def test_his_help_at_a_start_with_a_free_road_does_not_hang_on_the_road_in_play(self):
        from research.brain import helper
        from research.teamplay import play as stage
        with mock.patch.object(helper, "Helping") as made, helper.lent(3, road=False):
            stage.Shift("play", 10)
        self.assertEqual(made.call_args, mock.call("play", 10, first=3, everybody=False, road=False))


@unittest.skipUnless(torch, "PyTorch is not installed")
class TheShooter(unittest.TestCase):
    def test_his_own_swing_is_a_lesson_when_a_shot_came_of_it(self):
        from research.brain import swing
        T = 80
        s = dict(controls=np.zeros((T, 2, 4, 8), "f4"), played=np.ones((T, 2, 4, 8), "f4"), mask=np.ones((T, 2, 4), bool))
        s["played"][15:, 1, 1, 1] = 0                               # he turns in the middle of his swing
        hands = SimpleNamespace(began=[dict(t=10, who=1), dict(t=40, who=1), dict(t=60, who=2)])
        gave = np.zeros((T, 2, 4), "i1")
        gave[65:70, 1, 2] = 1                                       # there the teacher had the stick
        gave = swing.mine([None, SimpleNamespace(hands=hands)], gave)
        self.assertEqual(list(swing.pieces(gave)), [(1, 1, 10, 22), (1, 1, 40, 52)])
        with mock.patch.object(swing, "became", lambda s, gave: list(zip(swing.pieces(gave), (dict(kind="shot"), None)))):
            swing.own(s, gave)
        self.assertTrue((s["controls"][10:22, 1, 1, 5:] == 1).all())
        self.assertEqual((s["controls"].sum(), s["mask"][40:52, 1, 1].any(), (~s["mask"]).sum()), (36, False, 12))        # only the stick, and nothing else changed
        s["controls"][:], s["played"][15:, 1, 1, 1] = 0, 1          # his feet hold their keys, as the house player's do
        with mock.patch.object(swing, "became", lambda s, gave: [((1, 1, 10, 22), dict(kind="shot"))]):
            swing.own(s, gave)
        self.assertEqual((s["controls"].sum(), (s["controls"][10:22, 1, 1] == 1).all()), (96, True))

    def test_it_goes_into_every_file_and_into_no_lesson(self):
        from research.brain import apprentice as a, corpus, net
        from research.brain.player import factory
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, redirect_stdout(StringIO()):
            corpus.build(Path(d) / "lessons", smoke=True)
            for name in ("night", "night-2"):
                (Path(d) / name / "advice").mkdir(parents=True)
            (Path(d) / "night" / "brain").mkdir()
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(d) / "night" / "brain" / "brain.npz")
            line = ["--part", "learn", "--folder", str(Path(d) / "night-2"), "--tonight", str(Path(d) / "night"), "--pond", "--lessons", str(Path(d) / "lessons"), "--device", "cpu", "--windows", "2",
                    "--length", "16", "--every", "3", "--minutes", ".12", "--warm", "0"]
            self.assertEqual(a.main([*line, "--shooter"]), 0)
            with_, state = net.load(Path(d) / "night-2" / "newest.npz"), torch.load(Path(d) / "night-2" / "brain" / "state.pt", weights_only=True)
            self.assertFalse([k for part in state.values() if isinstance(part, dict) for k in part if str(k).startswith("shooter")])
            line[line.index("--minutes") + 1] = ".2"
            self.assertEqual(a.main(line), 0)                       # and without the switch it is gone again
            without = net.load(Path(d) / "night-2" / "newest.npz")
            self.assertIsNotNone(with_.shooter)
            self.assertIsNone(without.shooter)
            self.assertIsNotNone(factory(with_)().hands)

    def test_a_complete_yardstick_is_taken_from_any_night_before(self):
        from research.brain import apprentice as a, bar, exam
        with tempfile.TemporaryDirectory() as d:
            for name, before in (("night-3", "night-2"), ("night-2", "night"), ("night", None)):
                (Path(d) / name / "advice").mkdir(parents=True)
                (Path(d) / name / "start.json").write_text(json.dumps(dict(before=before)))
            for name in ("night-3", "night"):
                (Path(d) / name / "bar").mkdir()
            here = SimpleNamespace(folder=Path(d) / "night-4", tonight=Path(d) / "night-3")
            with mock.patch.object(bar, "plan", lambda: [1, 2]), mock.patch.object(exam, "marks", lambda folder: [1, 2] if folder.parent.name == "night" else [1]):
                self.assertEqual(a.yardstick(here), Path(d) / "night" / "bar")
            with mock.patch.object(bar, "plan", lambda: [1, 2]), mock.patch.object(exam, "marks", lambda folder: [1]):
                self.assertEqual(a.yardstick(here), Path(d) / "night-4" / "bar")


if __name__ == "__main__":
    unittest.main()
