"""The school book tells the truth: states, orders and mirrors against a small made-up game. No download."""

import json
import os
import shutil
import tempfile
import time
import unittest
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zipfile import BadZipFile
import io

try:
    import numpy as np
    import torch
    from research.brain import corpus, passes
    from research.replays import Game
except ImportError:
    torch = None

# A clock for corpus.py alone that never waits. Whoever takes time.sleep away from the whole process wakes up everything that still naps in it:
# a watch of the loop, left over from another test, then turned round and round until the machine had no memory left
QUICK = SimpleNamespace(**{**vars(time), "sleep": lambda seconds: None})


def made_up(rng, lengths=(200, 40, 330)):
    """Ten players and a puck who wander over the rink, in the shapes and with the rounding of a recorded game.
    The blades are where a known aim would put them (REFERENCE.md), and that aim comes back as a second result."""
    n = sum(lengths)
    walk = lambda size, step, limit: np.clip(np.cumsum(rng.normal(0, step, (n, *size)), 0) + rng.uniform(-.8, .8, size) * limit, -limit, limit)
    body, flag = np.zeros((n, 10, 13)), np.zeros((n, 10, 7), "i4")
    body[..., 0:2] = walk((10, 2), .15, np.array([20, 44]))
    body[..., 2:4] = walk((10, 2), .5, 9)
    turn = np.cumsum(rng.normal(0, .1, (n, 10)), 0) + rng.uniform(-3, 3, 10)
    body[..., 4], body[..., 5] = np.sin(turn), np.cos(turn)
    body[..., 6] = rng.random((n, 10))
    hand = rng.choice([-1, 1], (len(lengths), 10))
    side = np.repeat(hand, lengths, 0)
    aim = np.stack((55 + walk((10,), 1, 15), walk((10,), 3, 80)), -1)
    pitch, yaw = np.radians(aim[..., 0]), np.radians(aim[..., 1])
    r, f = 2.5 * np.cos(pitch) * np.sin(yaw) - .5 * side, 2.5 * np.cos(pitch) * np.cos(yaw) + .3
    body[..., 7] = body[..., 0] + r * body[..., 5] + f * body[..., 4]
    body[..., 9] = body[..., 1] - r * body[..., 4] + f * body[..., 5]
    body[..., 8] = .03
    body[..., 10:13] = walk((10, 3), 2, 40)
    flag[..., :4] = rng.random((n, 10, 4)) < (.2, .1, .1, .03)
    flag[..., 4:6], flag[..., 6] = rng.integers(-1, 2, (n, 10, 2)), rng.integers(-4, 5, (n, 10))
    puck = np.concatenate((walk((3,), .3, 1) * [20, .5, 44] + [0, .5, 0], walk((3,), 1, 30)), -1)
    mm = lambda a: (np.rint(a * 1000) / 1000).astype("f4")
    start = np.cumsum([0, *lengths])
    offset = np.concatenate([np.arange(k) + 7 for k in lengths])
    return Game("G001", "1572", mm(puck), mm(body), flag, np.zeros((n, 10, 2)), np.repeat(np.arange(len(lengths)), lengths), offset,
                np.ones(n), start, hand, np.ones(len(lengths), bool)), aim


def rehearsed():
    """A play by the book: slot 0 has the puck until tick 30 and passes, slot 1 has it from 60 to 100, shoots and scores."""
    n = 132
    body, flag, puck = np.zeros((n, 10, 13), "f4"), np.zeros((n, 10, 7), "i4"), np.zeros((n, 6), "f4")
    place = [(0, 0), (0, 12), (-9, -9), (9, -9), (0, -39), (-12, 20), (12, 20), (-12, 5), (12, 5), (3, 39)]
    body[..., :2], body[:, :5, 5], body[:, 5:, 5] = place, 1, -1
    body[..., 7:10] = body[..., [0, 0, 1]] * [1, 0, 1] + np.where(np.arange(10) < 5, 1, -1)[:, None] * [.3, 0, 1] + [0, .03, 0]
    speed = np.zeros(n)
    speed[31:61], speed[101:] = 12, 27
    puck[:, 5], puck[:, 0], puck[:, 1] = speed, .4, .05
    puck[:, 2] = 1.1 + np.cumsum(speed) / 30
    return Game("G002", "1692", puck, body, flag, np.zeros((n, 10, 2)), np.zeros(n, int), np.arange(n), np.ones(n), np.array([0, n]),
                np.ones((1, 10), int), np.ones(1, bool))


@unittest.skipUnless(torch, "PyTorch is not installed")
class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game, cls.aim = made_up(np.random.default_rng(1))
        cls.box = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.box.cleanup)
        with mock.patch("research.replays.load", lambda name, folder: cls.game), mock.patch.object(corpus, "wrists", lambda: (None, "stand-in")):
            for name in ("G001", "G085"):
                corpus.save(Path(cls.box.name) / f"{name}.npz", corpus.person(name, "elite", None))
        cls.lessons = corpus.Corpus(cls.box.name, seed=3, small=0)

    def source(self, b, T):
        """The ticks of the recording that a batch says it shows."""
        g, cut = self.game, corpus.END
        kept = np.concatenate([np.arange(a, z - cut) for a, z in zip(g.start, g.start[1:])])
        first = kept[b.tick.numpy()]
        ticks = first[:, None] + np.arange(-corpus.LAG, T)
        stretch = np.searchsorted(g.start, ticks, side="right") - 1
        self.assertTrue((stretch == stretch[:, :1]).all(), "A window crosses a gap")
        self.assertTrue((stretch[:, 0] == np.searchsorted(g.start, first + T, side="right") - 1).all(), "No order for the last tick")
        return ticks, stretch[:, 0]

    def test_states_and_orders(self):
        g, T = self.game, 16
        b = self.lessons.batch(300, T, mirror=0)
        ticks, stretch = self.source(b, T)
        now, old = ticks[:, 3:], ticks[:, :-3]
        for got, want in ((b.puck, g.puck[now]), (b.body, g.body[now]), (b.body3, g.body[old])):
            self.assertLess(np.abs(got.numpy() - want).max(), .0013)
        self.assertLess(np.abs(b.body.numpy() - g.body[now])[..., [0, 2, 3, 7, 8]].max(), 1e-5, "These are exact to the millimetre")
        self.assertTrue((b.flag.numpy() == g.flag[now]).all() and (b.flag3.numpy() == g.flag[old]).all())
        self.assertTrue((b.hand[:, 0].numpy() == g.hand[stretch]).all())
        # The order at tick t is the one the recording shows at t + 1. Never the one it shows at t.
        keys = g.flag[now + 1][:, :, corpus.SKATERS][..., [4, 5, 0, 1, 2, 6]]
        self.assertTrue((b.controls[..., :6].flatten(2, 3).numpy() == keys).all())
        keys = g.flag[now[:, 0]][:, corpus.SKATERS][..., [4, 5, 0, 1, 2, 6]]
        self.assertTrue((b.before[..., :6].flatten(1, 2).numpy() == keys).all())
        fallen = (g.flag[now][..., 3] + g.flag[now + 1][..., 3])[:, :, corpus.SKATERS] > 0
        self.assertTrue((b.mask.flatten(2).numpy() == ~fallen).all())

    def test_stick_angles(self):
        """The stand-in is the aim that puts the stick where the blade is two ticks later. wrists.py takes its place."""
        T = 8
        b = self.lessons.batch(200, T, mirror=0)
        ticks, _ = self.source(b, T)
        want = self.aim[ticks[:, 3:] + 2][:, :, corpus.SKATERS]
        self.assertLess(np.abs(b.controls[..., 6:].flatten(2, 3).numpy() - want).max(), .3)

    def test_better_angles_take_over(self):
        """With wrists.py its angles and its doubts go into the lessons, and older files are made again."""
        class Part:
            infer = staticmethod(lambda body, flag, hand, roles, start: (np.full((*body.shape[:2], 2), 12.34), body[..., 6] > .5, None))
        with tempfile.TemporaryDirectory() as box, mock.patch("research.replays.load", lambda name, folder: self.game):
            path = Path(box) / "G001.npz"
            with mock.patch.object(corpus, "wrists", lambda: (None, "stand-in")):
                corpus.save(path, corpus.person("G001", "elite", None))
                self.assertTrue(corpus.done(path))
            with mock.patch.object(corpus, "wrists", lambda: (Part, "new")):
                self.assertFalse(corpus.done(path))
                corpus.save(path, corpus.person("G001", "elite", None))
                self.assertTrue(corpus.done(path))
            b = corpus.Corpus(box, small=0).batch(50, 4, mirror=0)
        self.assertTrue(torch.allclose(b.controls[..., 6:], torch.tensor(12.34)))
        full = b.body[:, :, corpus.SKATERS, 6].view(b.mask.shape) > .5
        self.assertTrue(torch.equal(b.sure, b.mask & full) and 0 < b.sure.float().mean() < b.mask.float().mean())

    def test_mirror(self):
        """What a skater sees in the mirror: left and right change places, nothing else changes."""
        from phl_brains import FIELDS
        torch.manual_seed(0)
        n, T = 60, 6
        at, s, w = self.lessons.draw(n, T)
        flip = torch.ones(n, dtype=bool)
        plain, turned = (self.lessons.window(at, s, w, T, f) for f in (~flip, flip))
        turned.time, turned.remaining = plain.time, plain.remaining
        sideways = [f.split(".")[-1] in ("right", "vr", "stick_right", "hand", "x", "attack_right") or f == "vr" for f in FIELDS[:-8]]
        sign = torch.where(torch.tensor(sideways), -1., 1.)
        self.assertLess((plain.look() * sign - turned.look()).abs().max(), 2e-4)
        sign = torch.tensor([-1., 1, 1, 1, 1, -1, 1, -1])
        self.assertTrue(torch.equal(plain.controls * sign, turned.controls) and torch.equal(plain.mask, turned.mask))

    def test_drawing(self):
        """Rare moments come more often, and the weight takes it back."""
        b = self.lessons.batch(20000, 8)
        self.assertAlmostEqual(float(b.weight.mean()), 1, delta=.05)
        self.assertGreater(float(b.weight.max() / b.weight.min()), 1.5)
        again = corpus.Corpus(self.box.name, seed=3)              # with small line-ups too
        first, second = again.batch(5, 8), corpus.Corpus(self.box.name, seed=3).batch(5, 8)
        self.assertTrue(torch.equal(first.puck, second.puck) and torch.equal(first.controls, second.controls))
        self.assertEqual(self.lessons.names, ["G001"])
        self.assertEqual(corpus.Corpus(self.box.name, games="check").names, ["G085"])

    def test_what_came_after(self):
        with tempfile.TemporaryDirectory() as box, mock.patch("research.replays.load", lambda name, folder: rehearsed()):
            corpus.save(Path(box) / "G002.npz", corpus.person("G002", "ranked", None))
            lessons = corpus.Corpus(box)
        at = torch.tensor([3, 20, 40, 65, 95])
        n = len(at)
        b = lessons.window(at, torch.zeros(n, dtype=torch.long), torch.ones(n), 6, torch.zeros(n, dtype=torch.bool))
        t = at[:, None] + torch.arange(6)
        stop = 132 - corpus.END
        self.assertEqual(b.owner[:, 0].tolist(), [0, 0, -1, 1, 1])
        self.assertEqual(b.held[:, 0].tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(b.later[:, 0].tolist(), [1, 1, 1, 1, -2])
        self.assertTrue((b.goal == 1).all() and torch.allclose(b.goal_in, (stop - t) / 30))
        leaves, shoots = 30, 100                                        # the last tick on the stick
        self.assertEqual(b.passer[:, 0].tolist(), [0, 0, -1, -1, -1])
        self.assertEqual(b.receiver[:, 0].tolist(), [1, 1, -1, -1, -1])
        self.assertTrue(torch.allclose(b.pass_in[:2], (leaves - t[:2]) / 30, atol=.04) and (b.pass_in[2:] == 99).all())
        g = rehearsed()
        want = passes.marks(passes.Clip(g.puck, g.body, np.array([1, 1, 2, 2, 3] * 2), g.flag[..., 3]), overlooked=False)[t][..., corpus.SKATERS]
        self.assertTrue(np.array_equal(b.marks.flatten(2), want) and set(np.unique(want)) == {0, 1, 2})
        self.assertTrue((b.shot[:, 0] == 1).all() and torch.allclose(b.shot_in, (shoots - t) / 30, atol=.04))

    def test_small_line_ups(self):
        """Who has no part in the play goes: two reds far behind the puck, two blues who are beaten. Nothing changes for the others."""
        with tempfile.TemporaryDirectory() as box, mock.patch("research.replays.load", lambda name, folder: rehearsed()):
            corpus.save(Path(box) / "G002.npz", corpus.person("G002", "ranked", None))
            lessons = corpus.Corpus(box)
        at, s, one, no = torch.tensor([3, 65]), torch.zeros(2, dtype=torch.long), torch.ones(2), torch.zeros(2, dtype=torch.bool)
        gone = lessons.idle(at, 6)
        self.assertEqual([torch.nonzero(g).flatten().tolist() for g in gone], [[], [2, 3, 7, 8]])
        full, cut = lessons.window(at, s, one, 6, no), lessons.window(at, s, one, 6, no, gone)
        self.assertEqual((full.cut.tolist(), cut.cut.tolist()), ([False, False], [False, True]))
        self.assertEqual(cut.roles[1, 0].tolist(), [r * (k not in (2, 3, 7, 8)) for k, r in enumerate(full.roles[1, 0].tolist())])
        away = gone[1]
        for a, b in ((full.body, cut.body), (full.flag, cut.flag), (full.body3, cut.body3)):
            self.assertTrue(torch.equal(a[1][:, ~away], b[1][:, ~away]) and not b[1][:, away].any() and torch.equal(a[0], b[0]))
        there = ~away[list(corpus.SKATERS)].view(2, 4)
        self.assertTrue(torch.equal(cut.controls[1][:, there], full.controls[1][:, there]) and not cut.controls[1][:, ~there].any())
        self.assertTrue(cut.mask[1][:, there].all() and not cut.mask[1][:, ~there].any() and not cut.who[1][~there].any())
        self.assertEqual((cut.shot[1, 0].item(), cut.held[1, 0].item()), (1, 1))
        gone[1, 1] = True                                               # now the shooter himself: nobody can know who shoots
        blind = lessons.window(at, s, one, 6, no, gone)
        self.assertEqual((blind.shot[1, 0].item(), blind.held[1, 0].item()), (-2, -2))

    def test_small_only_cuts(self):
        """Whole windows are bit for bit the same with and without small line-ups. Only "train" cuts by itself. In a cut window
        a goal counts only if nobody who was taken away has a part in the play before it."""
        with tempfile.TemporaryDirectory() as box, mock.patch("research.replays.load", lambda name, folder: rehearsed()):
            for name in ("G002", "G085"):
                corpus.save(Path(box) / f"{name}.npz", corpus.person(name, "ranked", None))
            off, on, check, every = (corpus.Corpus(box, seed=5, games=g, small=k) for g, k in (("train", 0), ("train", None), ("check", None), ("check", 1)))
        for _ in range(3):
            a, b = off.batch(90, 6), on.batch(90, 6)
            self.assertFalse(a.cut.any() or check.batch(90, 6).cut.any())
            self.assertTrue(b.cut.any() and every.batch(90, 6).cut.any())
            for f in fields(a):
                if f.name != "cut":
                    self.assertTrue(torch.equal(getattr(a, f.name)[~b.cut], getattr(b, f.name)[~b.cut]), f.name)
            self.assertTrue((b.weight > 0).all() and (b.roles[b.cut] == 0).any(-1).all())
        at, j = (k.flatten() for k in torch.meshgrid(torch.arange(corpus.LAG, on.ticks - 6), torch.arange(8), indexing="ij"))
        s = on.stretch[at]
        fits = (at >= on.start[s] + corpus.LAG) & (at + 6 <= on.stop[s])
        at, j, s, n = at[fits], j[fits], s[fits], int(fits.sum())            # everybody is taken away once at every moment
        gone = torch.zeros(n, 10, dtype=torch.bool)
        gone[torch.arange(n), torch.tensor(corpus.SKATERS)[j]] = True
        b = on.window(at, s, torch.ones(n), 6, torch.zeros(n, dtype=torch.bool), gone)
        back = torch.tensor([bool((on.play[a:z] & 2 ** k).any()) for a, z, k in zip(at.tolist(), on.stop[s].tolist(), j.tolist())])
        self.assertTrue(torch.equal(b.goal, torch.where(back, 0, on.goal[s])[:, None].expand(-1, 6)))
        self.assertTrue(torch.equal(b.goal_in == 99, back[:, None].expand(-1, 6)))
        self.assertTrue(all((back[on.goal[s] != 0] == k).any() for k in (True, False)), "both kinds must be there, or this test says nothing")

    def test_line_ups_come_equally_often(self):
        """Who stays is found by a fast way: a plain count says the same. All line-ups that exist have the same chance."""
        lessons, T = corpus.Corpus(self.box.name), 8
        stay, total, fair = lessons.cuts(T)
        can, crews = 0, {}
        for a, z in zip(lessons.start.tolist(), lessons.stop.tolist()):
            for t in range(a, z):
                men = int(np.bitwise_or.reduce(lessons.play[t:min(t + T + 30, z)].numpy()))
                self.assertEqual(men, stay[t])
                chance = (total[t] - (total[t - 1] if t else 0)).item()
                self.assertEqual(chance > 0, a + corpus.LAG <= t <= z - T and 0 < men < 255 and men == lessons.play[t])
                crew = tuple(sorted((bin(men & 15).count("1"), bin(men >> 4).count("1"))))
                crews[crew if crew[0] else 0] = crews.get(crew if crew[0] else 0, 0) + chance
                can += chance > 0
        there = [v for v in crews.values() if v]
        self.assertEqual(can, fair)
        self.assertGreaterEqual(len(there), 2, crews)
        np.testing.assert_allclose(there, 1)

    def test_cut_is_like_a_real_shift(self):
        """A cut window is, bit for bit, a shift in which these seats were empty from the start: state, orders, masks and what is seen."""
        from phl_brains.ctu import openings, verify
        with np.load(Path(verify.__file__).with_name("reference.npz"), allow_pickle=False) as z:
            tape = {k: z[k][:120] for k in ("b", "f")} | {"commands": z["commands"][:119]}
        roles, away = openings.schedule(["D03"])[0].roles.copy(), [1, 3, 6, 7, 8]
        empty = dict(tape, b=tape["b"].copy(), commands=tape["commands"].copy())
        empty["b"][:, away] = empty["commands"][:, away] = 0
        fewer = np.where(np.isin(np.arange(10), away), 0, roles)
        with tempfile.TemporaryDirectory() as box:
            for name, t, r in (("full", tape, roles), ("real", empty, fewer)):
                corpus.save(Path(box) / f"{name}.npz", corpus.parted(name, [("D03", corpus.shift(t, r, "house", "house"))])[name])
            full, real = (corpus.Corpus(box, games=[name], seed=2) for name in ("full", "real"))
        at, s, flip = torch.arange(3, 83, 8), torch.zeros(10, dtype=torch.long), torch.arange(10) % 2 > 0
        gone = torch.zeros(10, 10, dtype=torch.bool)
        gone[:, away] = True
        a, b = full.window(at, s, torch.ones(10), 32, flip, gone), real.window(at, s, torch.ones(10), 32, flip)
        for name in ("puck", "body", "flag", "hand", "roles", "body3", "flag3", "controls", "before", "mask", "sure", "who"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        self.assertTrue(torch.equal(a.look(), b.look()))
        seats = torch.tensor([k in away for k in corpus.SKATERS]).view(2, 4)
        self.assertFalse(a.mask[:, :, seats].any() or a.controls[:, :, seats].any() or a.before[:, seats].any())

    def test_roles(self):
        b = self.lessons.batch(4, 8)
        self.assertTrue((b.roles[:, 0].sort(-1).values == torch.tensor([1, 1, 1, 1, 2, 2, 2, 2, 3, 3])).all())
        self.assertTrue((b.roles[:, :, [4, 9]] == 3).all())

    def test_build_goes_on(self):
        """A pack that never arrives, a stop by the clock and a broken file: the rest is built, the same call again goes on."""
        def fetch(number, folder):
            asked.append(number)
            if number == 8:
                raise ValueError("The download is incomplete")
        asked, wanted = [], [f"G{i:03d}" for i in range(71, 91)]
        with tempfile.TemporaryDirectory() as box, mock.patch("research.replays.load", lambda name, folder: self.game), \
                mock.patch("phl_brains.challenge.archive.fetch", fetch), mock.patch.object(corpus, "time", QUICK), \
                mock.patch("research.replays.ARRAYS", Path(box) / "none"), mock.patch("builtins.print"):
            out = Path(box) / "lessons"
            count, missing = corpus.build(out, box, only=wanted[:12] + ["G113", "G131"])
            self.assertEqual((count, len(missing), asked), (2, 10, [9, 8, 8, 8]))
            self.assertEqual(sorted(f.name for f in out.iterdir()), ["G081.npz", "G082.npz"], "Closed games or halves of files")
            (out / "G081.npz").write_bytes(b"half a file")
            before = (out / "G082.npz").stat().st_mtime_ns
            count, missing = corpus.build(out, box, only=wanted[10:])
            self.assertEqual((count, missing), (10, []))
            self.assertEqual(before, (out / "G082.npz").stat().st_mtime_ns, "A finished game was made again")
            count, missing = corpus.build(Path(box) / "late", box, limit=1e-9, only=wanted[10:])
            self.assertEqual((count, missing), (0, wanted[10:]))

    def test_holes_in_the_folder(self):
        """No check game, and files that no loader can read: learning goes on with what is good."""
        with tempfile.TemporaryDirectory() as box, mock.patch("builtins.print") as said:
            box = Path(box)
            said.words = lambda: " ".join(c.args[0] for c in said.call_args_list)
            for name in ("E01", "E02"):
                shutil.copy(Path(self.box.name) / "G001.npz", box / f"{name}.npz")
            self.assertEqual((corpus.Corpus(box).names, corpus.Corpus(box, games="check").names), (["E01"], ["E02"]))
            with np.load(box / "E01.npz", allow_pickle=False) as z:
                self.assertEqual(set(z.files), {*corpus.NEEDED, "info"}, "a new array would make every machine build all lessons again")
            self.assertIn("SUMMARY lessons: no check game is there", said.words())
            for k in range(3, 32):
                shutil.copy(box / "E01.npz", box / f"G0{k:02d}.npz")
            stand_in = [f"G0{k}" for k in range(27, 32)]
            self.assertEqual(corpus.choose(box, "check"), stand_in)
            for word in ("train", "people"):
                self.assertFalse(set(stand_in) & set(corpus.choose(box, word)), "A game that checks is learned from")
            shutil.copy(box / "E01.npz", box / "G086.npz")
            self.assertEqual(corpus.choose(box, "check"), ["G086"])
            self.assertEqual(len(corpus.choose(box, "train")), 31)
            whole = (box / "E01.npz").read_bytes()
            hurt = bytearray(whole)
            hurt[len(whole) // 3] ^= 1
            for name, data in (("G007", np.random.default_rng(0).bytes(300_000)), ("G008", whole[:len(whole) // 2]), ("G009", bytes(hurt)), ("G010", b"")):
                (box / f"{name}.npz").write_bytes(data)
            with np.load(box / "E01.npz", allow_pickle=False) as z:
                old = {k: z[k] for k in z.files if k != "owner"}
            corpus.save(box / "G011.npz", old)
            lessons = corpus.Corpus(box)
            self.assertIn("left out: G007 G008 G009 G010 G011", said.words())
            self.assertEqual(len(lessons.names), 26)
            self.assertEqual(lessons.batch(4, 8).controls.shape, (4, 8, 2, 4, 8))
            self.assertEqual([corpus.done(box / f"{n}.npz") for n in ("G007", "G008", "G009", "G010", "G011", "G113")], [False] * 6)

    def test_the_exam_stays_unseen(self):
        """No shift from D01 or D02 is in a lesson, counted from the finished files. They only check. The colours stay right."""
        from phl_brains.ctu import openings, verify
        with np.load(Path(verify.__file__).with_name("reference.npz"), allow_pickle=False) as z:
            r = {k: z[k][:60] for k in ("b", "f", "commands")}
        roles = openings.schedule(["D01"])[0].roles.tolist()

        def read(folder):
            for j in range(1, 13):
                yield j, dict(start=f"D{(j + 1) // 2:02d}", roles=roles, goal=0), {k: a[:40 + j + (k != "commands")] for k, a in r.items()}

        def facts(name):
            with np.load(out / f"{name}.npz", allow_pickle=False) as z:
                return json.loads(str(z["info"]))["starts"], [corpus.WHO[k] for k in z["who"][:, 0]], np.diff(z["start"]).tolist()

        with tempfile.TemporaryDirectory() as box, mock.patch.object(corpus, "series", lambda: {"duels": ("Drive", "Rush", read)}), mock.patch("builtins.print"):
            out = Path(box)
            corpus.build(out, only=["duels"])
            self.assertEqual(sorted(p.stem for p in out.iterdir()), ["duels", "held-duels"])
            self.assertEqual(facts("duels"), (["D03", "D03", "D04", "D04", "D05", "D05", "D06", "D06"], ["Drive", "Rush"] * 4, [*range(45, 53)]))
            self.assertEqual(facts("held-duels"), (["D01", "D01", "D02", "D02"], ["Drive", "Rush"] * 2, [*range(41, 45)]))
            first = (out / "duels.npz").stat().st_mtime_ns
            corpus.build(out, only=["duels"])
            self.assertEqual(first, (out / "duels.npz").stat().st_mtime_ns, "Finished files were made again")
            (out / "held-duels.npz").unlink()
            corpus.build(out, only=["duels"])
            self.assertTrue((out / "held-duels.npz").exists())
            # an older file with every start in it, and one that does not say where its shifts begin
            shifts = [(leg["start"], corpus.shift(tape, roles, "house", "house")) for _, leg, tape in read(None)]
            with mock.patch.object(corpus, "HELD", ()):
                corpus.save(out / "old.npz", corpus.parted("old", shifts)["old"])
            corpus.save(out / "older.npz", corpus.lesson("older", [s for _, s in shifts], source="bots"))
            self.assertEqual({word: corpus.choose(out, word) for word in ("train", "bots", "held", "check")},
                             dict(train=["duels"], bots=["duels"], held=["held-duels", "old"], check=["held-duels", "old"]))
            with self.assertRaises(KeyError):
                corpus.bots("duels", box, ("Drive", "Rush", lambda folder: ((j, {"roles": roles, "goal": 0}, tape) for j, _, tape in read(None))))

    def test_same_as_the_hook(self):
        """The bundled shifts of bots: the picture is the one that the hook gives in the game, the orders are the real ones."""
        from phl_brains.ctu import openings, verify
        from research.teamplay import observe
        with np.load(Path(verify.__file__).with_name("reference.npz"), allow_pickle=False) as z:
            b, f, orders, ends = (z[k] for k in ("b", "f", "commands", "ends"))
        role = openings.schedule(["D01"])[0].roles
        with tempfile.TemporaryDirectory() as box:
            for name, arrays in corpus.bundled().items():
                corpus.save(Path(box) / f"{name}.npz", arrays)
            lessons = corpus.Corpus(box, games="all")
        place = [k for info in lessons.info for k in info["starts"]]
        self.assertEqual(sorted(place), list(openings.DEV))
        rng, at = np.random.default_rng(0), []
        for k, (a, z) in enumerate(zip([0, *ends], ends)):
            at += [(k, a, t) for t in rng.choice(np.arange(3, z - a - 1), 5, replace=False)]
        s = torch.tensor([place.index(openings.DEV[k]) for k, *_ in at])
        w = lessons.window(lessons.start[s] + torch.tensor([t for *_, t in at]), s, torch.ones(30), 1, torch.zeros(30, dtype=bool))
        w.time = torch.tensor([[t / 30] for *_, t in at])
        w.remaining = 30 - w.time
        want = np.array([[observe(b[a + t], b[a + t - 3], f[a + t, 4:10], role, side, t, 900)[0] for side in (0, 1)] for _, a, t in at])
        off = np.abs(w.look()[:, 0].numpy() - want)
        self.assertLess(off.max(), .01, np.unravel_index(off.argmax(), off.shape))
        self.assertLess(np.median(off), 5e-4)
        real = np.array([orders[a + t][list(corpus.SKATERS), :8] for _, a, t in at])
        self.assertLess(np.abs(w.controls[:, 0].flatten(1, 2).numpy() - real).max(), .0051)
        self.assertEqual({corpus.WHO[k] for k in w.who.flatten().tolist()}, {"house"})

    def test_table(self):
        """The table for the page: every kind of line-up has its row, and the shares of the drawn windows add up."""
        rows = [[c.strip() for c in r.split("|")[1:-1]] for r in corpus.table(self.box.name, 8).splitlines()[2:16]]
        self.assertEqual([len(r) for r in rows], [7] * 14)
        self.assertEqual(rows[0][0], "4v4")
        for column in (5, 6):
            self.assertAlmostEqual(sum(float(r[column]) for r in rows), 100, delta=.7)
        self.assertGreater(sum(float(r[5]) for r in rows[1:]), sum(float(r[6]) for r in rows[1:]), "the cut brings small line-ups")

    def test_one_broken_game_does_not_cost_the_others(self):
        from phl_brains.challenge import archive
        facts = corpus.sample("E01", "train")

        def person(name, tier, packs):
            if name == "G082":
                raise BadZipFile("a power cut")
            return facts
        with tempfile.TemporaryDirectory() as box, mock.patch.object(corpus, "person", person), mock.patch.object(corpus, "series", dict), \
                mock.patch.object(archive, "fetch", lambda *a: None), mock.patch("builtins.print"):
            _, missing = corpus.build(box, only=["G081", "G082", "G083"])
            self.assertEqual((missing, sorted(p.name for p in Path(box).iterdir())), (["G082"], ["G081.npz", "G083.npz"]))

    def test_a_damaged_small_copy_is_made_again(self):
        from research import replays
        n = 40
        raw = dict(ice=np.ones((n, 6), "i4"), skaters=np.arange(n * 10 * 25, dtype="i4").reshape(n, 10, 25), shift=np.zeros(n, "i4"), offset=np.arange(n), period=np.ones(n, "i4"),
                   start=np.array([0, n]), hand=np.ones((1, 10), "i4"), last=np.array([True]), build="B1")
        with tempfile.TemporaryDirectory() as box, mock.patch.object(replays, "ARRAYS", Path(box)), mock.patch.object(replays, "read", lambda *a: dict(raw)) as _:
            first = replays.load("G001")
            for damage in b"", b"PK half a file", (Path(box) / "G001.npz").read_bytes()[:700]:
                (Path(box) / "G001.npz").write_bytes(damage)
                self.assertTrue(np.array_equal(replays.load("G001").flag, first.flag))
                self.assertTrue(np.array_equal(replays.load("G001").flag, first.flag))       # the new copy
            self.assertEqual(len(list(Path(box).iterdir())), 1)

    def test_a_download_that_broke_off_is_fetched_again(self):
        from examples import rink
        from examples.craft import shifts
        from examples.drive import duels
        body = b"twelve shifts"
        n, h = len(body), sha256(body).hexdigest()
        ways = (lambda d, on=True: duels.verified(d / "stock", "x.zip", on, assets={"x.zip": (n, h)}, base=""), lambda d, on=True: shifts.verified(d / "craft", "x", ".zip", on),
                lambda d, on=True: rink.verified("x", d / "rink", on))
        with mock.patch.object(duels, "urlopen", lambda *a, **k: io.BytesIO(body)), mock.patch.object(shifts, "urlopen", lambda *a, **k: io.BytesIO(body)), \
                mock.patch.dict(shifts.PACKS, {"x": (n, h, n, h)}), mock.patch.object(rink, "spec", lambda name: (n, h, None)), mock.patch.object(rink, "download", lambda *a: body):
            for get in ways:
                with tempfile.TemporaryDirectory() as box, mock.patch.object(corpus, "time", QUICK), mock.patch.object(corpus, "bots", lambda name, folder, how: how(folder)), \
                        mock.patch("builtins.print"):
                    self.assertEqual(corpus.stubborn("x", lambda: corpus.published("x", Path(box), get)), body)          # nothing there
                    file, = Path(box).glob("*/*")                                                                         # and no .part left
                    file.write_bytes(body[:5])
                    self.assertEqual(corpus.stubborn("x", lambda: corpus.published("x", Path(box), get)), body)
                    self.assertEqual(sorted((p.name, p.read_bytes()) for p in file.parent.iterdir()), [("x.zip", body), ("x.zip.bad", body[:5])])
                    self.assertEqual(get(Path(box), False), body)

    def test_smoke(self):
        """The command alone: lessons from the clips in the checkout, in their own folder, in the same shapes, with a part for checks."""
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as box, mock.patch.dict(corpus.SMOKE, {"E01": "train", "E08": "dev"}, clear=True), \
                mock.patch("sys.argv", ["corpus", "--smoke"]), mock.patch("builtins.print") as said:
            try:
                os.chdir(box)
                corpus.main()
                self.assertFalse(corpus.FOLDER.exists())
                for games, name in (("train", "E01"), ("check", "E08")):
                    lessons = corpus.Corpus(corpus.TRIAL, games=games)
                    self.assertEqual(lessons.names, [name])
                    self.assertEqual(tuple(lessons.batch(3, 16).look().shape), (3, 16, 2, 4, 152))
            finally:
                os.chdir(here)
        self.assertIn("SUMMARY lessons: 2 files", " ".join(str(c.args[0]) for c in said.call_args_list))


if __name__ == "__main__":
    unittest.main()
