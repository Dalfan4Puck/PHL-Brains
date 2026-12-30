"""Tests for research/brain/swing.py: a whole shot is a lesson, one that is cut off is none, and the number that says whether he knows how it goes on."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "PyTorch is not installed")
class TheSwing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from research.brain import corpus
        cls.box = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.box.cleanup)
        with redirect_stdout(StringIO()):
            corpus.build(Path(cls.box.name), smoke=True)            # clips of people and six shifts of the house player, they lie in the checkout
        cls.train, cls.check = (corpus.Corpus(cls.box.name, games=word, small=0) for word in ("train", "check"))

    def test_the_beginning_of_a_cut_off_swing_is_no_lesson(self):
        from research.brain import swing
        busy, mask = np.zeros((40, 2, 4), "i1"), np.ones((40, 2, 4), bool)
        busy[3:15, 0, 1], busy[20:32, 0, 1], busy[20:32, 1, 2] = 6, 2, 6
        mask[5:15, 0, 1] = mask[31, 1, 2] = False                   # the stick did not follow: after two words, and at the last one
        right = mask.copy()
        right[3:15, 0, 1] = right[20:32, 1, 2] = False
        np.testing.assert_array_equal(swing.mend(mask, busy), right)
        np.testing.assert_array_equal(swing.mend(right, busy), right)               # a file that is made so stays as it is
        old = mask.copy()                                           # an older file does not say what he was busy with: the three words before the cut
        old[2:5, 0, 1] = old[28:31, 1, 2] = False
        np.testing.assert_array_equal(swing.mend(mask), old)
        self.assertTrue(mask[3, 0, 1])                              # and nobody changes what he got

    def test_every_lesson_of_the_store_holds_a_whole_swing(self):
        from research.brain import learn, net, swing
        which = swing.stored(self.train)
        self.assertGreater(len(which[0]), 0)
        self.assertEqual(len(swing.stored(self.train, never=("T0",))[0]), 0)
        x = swing.lesson(self.train, which, 32, 48, np.random.default_rng(0))
        self.assertEqual(x.heavy.shape, x.mask.shape)
        for line in range(0, 64, 2):
            both = x.heavy[:, line:line + 2]
            (t, side, seat) = ((both == swing.HEAVY).nonzero()).T
            self.assertEqual((len(t), len(set(side.tolist())), len(set(seat.tolist()))), (12, 1, 1))           # one man, nine words before the release to two after it
            self.assertTrue(12 <= int(t[0]) + 9 <= 43)
            self.assertTrue(x.mask[t, line + side, seat].all())
            self.assertGreaterEqual(float(x.controls[int(t[0]) - 1:int(t[-1]) + 1, line + int(side[0]), int(seat[0]), 7].diff().abs().sum()), 30)
        self.assertEqual(set(x.who.unique().tolist()), {net.WHO.index("teacher"), net.WHO.index("Brain") + 3 * net.LUCK})
        brain = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16)
        loss = lambda: learn.loss(brain, x, torch.Generator().manual_seed(1), numb=.9)[1]
        ten = loss()
        x.heavy = None
        self.assertNotAlmostEqual(float(ten["yaw"]), float(loss()["yaw"]), places=4)                              # they do count more

    def test_the_swings_that_the_teacher_gave_in_a_shift(self):
        """The same shots as in the store, also when our brain held the stick until he began. Not when he did not hold it, or when it is no lesson."""
        from research.brain import corpus, swing
        for tick, one, slot in zip(*(q.tolist() for q in swing.stored(self.train, ("shots",)))):
            at = int(self.train.start[one]) + corpus.LAG
            b = self.train.window(torch.tensor([at]), torch.tensor([one]), torch.ones(1), int(self.train.stop[one]) - at, torch.zeros(1, dtype=torch.bool))
            s = {k: getattr(b, k)[0].numpy() for k in ("puck", "body", "flag", "roles", "controls", "mask")}
            s["roles"] = s["roles"][0]
            shot, = (e for e in swing.taught(dict(s, played=s["controls"])) if e[1:] == (slot // 5, slot % 5, 6) and abs(e[0] - tick + at) < 2)          # the two counts differ by one word
            t, side, j, _ = shot
            for changed, found in ((slice(t - 9, t - 6), True), (slice(t - 2, t - 1), False)):
                played = s["controls"].copy()
                played[changed, side, j, 7] += 20
                self.assertEqual(shot in swing.taught(dict(s, played=played)), found)
            mask = s["mask"].copy()
            mask[t - 9, side, j] = False
            self.assertNotIn(shot, swing.taught(dict(s, played=s["controls"], mask=mask)))

    def test_a_shelf_gives_the_swings_of_our_own_shifts(self):
        from research.brain import apprentice as a, swing
        T, rng = 120, np.random.default_rng(0)
        shelf = a.Shelf({})
        s = dict(puck=np.zeros((T, 6), "f4"), body=np.zeros((T + 3, 10, 13), "f4"), flag=np.zeros((T + 3, 10, 7), "i1"), hand=np.ones(10, "f4"), roles=np.array([1, 1, 0, 0, 3] * 2), time=np.arange(T) / 30,
                 remaining=np.arange(T)[::-1] / 30, controls=np.zeros((T, 2, 4, 8), "f4"), played=np.zeros((T, 2, 4, 8), "f4"), mask=np.ones((T, 2, 4), bool), swings=[(70, 1, 0)], helped=False)
        s = {k: v.astype("f4") if isinstance(v, np.ndarray) and v.dtype == np.float64 else v for k, v in s.items()}
        s["controls"][..., 7] = np.arange(T)[:, None, None] / 10    # his yaw says at which decision we are
        shelf.add("advice", "advice/0001", s)
        shelf.add("advice", "advice/0002", {**s, "swings": []})
        x = shelf.batch("advice", 20, 48, mirror=0, swings=True)
        for line in range(1, 40, 2):
            t, seat = ((x.heavy[:, line] == swing.HEAVY).nonzero()).T
            self.assertEqual((len(t), set(seat.tolist())), (12, {0}))
            self.assertAlmostEqual(float(x.controls[int(t[0]) + 9, line, 0, 7]), 7., places=4)                       # the release is his decision 70
        self.assertTrue((x.heavy[:, ::2] == 1).all())
        self.assertEqual(shelf.done["advice"].tolist(), [0, 0])      # it does not use up the shift
        self.assertFalse(hasattr(shelf.batch("advice", 4, 48), "heavy"))

    def test_when_a_big_swing_begins(self):
        """CLAUDE-DOUBTER's count: the puck on the blade, 60 degrees in five words, the next one ten words later."""
        from research.brain import swing
        s = dict(puck=np.zeros((60, 6), "f4"), body=np.full((60, 10, 13), 9., "f4"), played=np.zeros((60, 2, 4, 8), "f4"), controls=np.zeros((60, 2, 4, 8), "f4"))
        s["body"][:50, 1, 7:10] = .3                                # the blade of red's second skater, half a metre from the puck until word 50
        for orders, words in (("played", (20,)), ("controls", (10, 40, 54))):
            for t in words:
                s[orders][t:t + 6, 0, 1, 7] = 15 * np.arange(1, 7)
                s[orders][t:t + 6, 1, 1, 7] = 15 * np.arange(1, 7)  # he has no puck
        s["played"][32:38, 0, 1, 7] = 9 * np.arange(1, 7)           # not wide enough
        seats = np.zeros((2, 4), bool)
        self.assertEqual(swing.begins(s, seats), [0, 0])
        seats[:] = True
        self.assertEqual(swing.begins(s, seats), [1, 2])

    def test_the_number_is_the_chance_of_the_right_yaw(self):
        from research.brain import net, swing
        asked = swing.quiz(self.check)                              # shots of D01 and D02
        x, t, line, seat = asked
        self.assertEqual(len(t), 3 * len(swing.stored(self.check, ("shots",))[0]))
        self.assertTrue((x.controls[t, line, seat, 7] - x.controls[t - 1, line, seat, 7]).abs().max() > 8)           # there his stick turns fast

        class Knows:
            sure = True

            def start(self, n, device):
                return None

            def __call__(self, obs, roles, memory, last, *more):
                every, numb = more[2], more[3]
                assert every.all() and numb.any()
                return x.tokens, None

            def scores(self, z, tokens):
                table = torch.nn.functional.one_hot(z[:, 1], net.SIZES[1]).float() if self.sure else torch.full((len(z), net.SIZES[1]), 1 / net.SIZES[1])
                return [None, (table + 1e-12).log(), None, None]

        him = Knows()
        self.assertAlmostEqual(swing.knows(him, asked), 1, places=4)
        him.sure = False
        self.assertLess(swing.knows(him, asked), .15)

    def test_the_learner_reads_whole_swings_and_says_the_number(self):
        """One of them stands in a file of house.py, as in the first run. It does not say which seats were ours."""
        from research.brain import apprentice as a, net
        T = 200
        old = dict(puck=np.zeros((T, 6), "f4"), body=np.full((T, 10, 13), 50, "f4"), flag=np.zeros((T, 10, 7), "i1"), hand=np.ones(10, "f4"), roles=np.array([1, 1, 0, 0, 3] * 2), time=np.arange(T) / 30,
                   remaining=np.arange(T)[::-1] / 30, body_past=np.full((3, 10, 13), 50, "f4"), flag_past=np.zeros((3, 10, 7), "i1"), controls=np.zeros((T, 2, 4, 8), "f4"), mask=np.ones((T, 2, 4), bool),
                   busy=np.zeros((T, 2, 4), "i1"), his=np.ones((2, 4), bool), facts=np.array(json.dumps(dict(name="2v2-D03-blue-1", start="D03", mode="2v2-g"))))
        old["busy"][100:112, 1, 0], old["controls"][100:112, 1, 0, 7] = 6, np.linspace(8, 96, 12)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, redirect_stdout(StringIO()) as said:
            for name in ("night", "night-2", "tonight"):
                (Path(d) / name / "advice").mkdir(parents=True)
            (Path(d) / "night" / "brain").mkdir()
            (Path(d) / "night" / "answers").mkdir()
            np.savez_compressed(Path(d) / "night" / "answers" / "2v2-D03-blue-1.npz", **old, played=old["controls"])
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(d) / "night" / "brain" / "brain.npz")
            line = ["--part", "learn", "--folder", str(Path(d) / "night-2"), "--tonight", str(Path(d) / "night"), "--pond", "--lessons", self.box.name, "--device", "cpu", "--windows", "2", "--length", "16",
                    "--every", "4", "--minutes", ".2", "--warm", "0"]
            self.assertEqual(a.main(line), 0)
            now = json.loads(torch.load(Path(d) / "night-2" / "brain" / "state.pt", weights_only=True)["now"])
            line[line.index("--minutes") + 1] = ".3"               # stopped, and the same line again with a later end
            self.assertEqual(a.main(line), 0)
            later = json.loads(torch.load(Path(d) / "night-2" / "brain" / "state.pt", weights_only=True)["now"])
            told = json.loads((Path(d) / "night-2" / "others.json").read_text())["line"]
        self.assertRegex(told, r"swing: the right yaw in the middle of the teacher's shots \d+\.\d% \(2 shots that he has never read\)\. He learns from 3 whole shots and passes, 1 of the house player against us, 0 in our seats, 0 in LEVEL's matches, 2 published, each read \d+ times\. 1 of the first three kinds are shots")
        self.assertEqual(now["swung"], 2 * now["lessons"]["swings"])
        self.assertAlmostEqual(now["lessons"]["swings"], now["step"] / 6, delta=2)
        self.assertGreater(later["step"], now["step"])
        self.assertGreaterEqual(later["swung"], now["swung"])

    def test_a_third_night_finds_the_shifts_of_the_first(self):
        from research.brain import apprentice as a
        with tempfile.TemporaryDirectory() as d:
            for name, before in (("night-2", "night"), ("night", None), ("tonight", None)):
                (Path(d) / name / "advice").mkdir(parents=True)
                if before:
                    (Path(d) / name / "start.json").write_text(json.dumps(dict(before=before)))
            (Path(d) / "tonight" / "advice").rmdir()                # the first run has answers in its place
            names = [q.name for q in a.earlier(SimpleNamespace(tonight=Path(d) / "night-2"))]
            self.assertEqual(names, ["night-2", "night", "tonight"])
            self.assertEqual([q.name for q in a.earlier(SimpleNamespace(tonight=Path(d) / "tonight"))], ["tonight"])


if __name__ == "__main__":
    unittest.main()
