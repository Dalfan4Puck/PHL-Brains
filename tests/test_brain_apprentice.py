"""The apprentice's lessons: what our brain saw, what the teacher would have done there, and what our brain did itself."""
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


def weights():
    from phl_brains.ctu import assets
    try:
        return assets.weights(None)
    except ValueError:
        return None


@unittest.skipUnless(torch, "needs PyTorch")
class TheApprentice(unittest.TestCase):
    """A shift that lies in the checkout. Somebody else skates in slot 0, and the house player says what he would do there."""

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        from phl_brains.ctu import openings
        from research.brain import house
        facts, get = house.bundled(121)
        cls.play, cls.orders = openings.schedule(["D01"], "5v5")[0], get()["commands"].copy()
        cls.tape = dict(get(), commands=cls.orders.copy())
        cls.tape["commands"][:, 0, 0] = 1                       # somebody else skates in slot 0, always to one side
        cls.tape["commands"][:, 0, 6] = 40
        cls.sheet = house.sheet(cls.tape, cls.play, cls.orders, np.zeros(cls.orders.shape[:2], "i1"), 0, 900)
        cls.sheet["ours"] = np.array([[True, False, False, False], [False] * 4])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def folder(self, d, name="0001", **facts):
        from research.brain import apprentice as a
        after, _ = a.ending(self.sheet, 1)
        a.save(Path(d) / f"{name}.npz", {**{k: self.sheet[k] for k in (*a.STATE, "ours")}, **after, "facts": np.array(json.dumps(dict(dict(start="5v5-G060-1", link=[]), **facts)))})

    def shelf(self, *folders, **more):
        from research.brain import apprentice as a
        shelf = a.Shelf(dict(advice=folders), **more)
        shelf.look()
        return shelf

    def test_every_line_up_meets_every_place_and_both_ways(self):
        from research.brain import apprentice as a
        shifts = [a.plan(k) for k in range(78)]
        self.assertEqual(shifts[0][:3], shifts[1][:3])          # the same opening twice, once for each way to play
        self.assertEqual([way for *_, way in shifts], ["teacher", "good"] * 39)
        self.assertEqual(len({(name, places) for name, _, places, _ in shifts}), 31)       # ten line-ups, red, blue and both, and a man alone on the ice
        self.assertEqual({places for name, _, places, _ in shifts if name == "1v0"}, {"red"})
        self.assertEqual({a.plan(k)[0] for k in range(208) if a.road(k)}, set(a.CYCLE))       # free roads come in all line-ups, in one opening of four, and never in the control
        self.assertEqual(sum(a.road(k) for k in range(416)), 104)
        self.assertEqual(sum(a.helped(k) and a.plan(k)[3] == "good" for k in range(416) if a.road(k)), 26)
        self.assertFalse(any(a.road(k) and k // 2 % a.CONTROL == a.CONTROL - 1 for k in range(416)))
        self.assertEqual({name for name, *_ in shifts}, {"1v0", "1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5"})
        for name in a.CYCLE:                                    # every opening of a line-up in turn, none left out
            here = [j for x, j, _, _ in shifts[::2] if x == name]
            self.assertEqual(here, list(range(len(here))))
        self.assertTrue(all(sum(p == "both" for _, _, p, _ in shifts[r:r + 26:2]) in (3, 4, 5) for r in (0, 26, 52)))
        self.assertEqual([a.plan(k, 1)[:3] for k in range(39)], [x[:3] for x in shifts[::2]])
        self.assertAlmostEqual(sum(a.shares(0).values()), 1)
        self.assertAlmostEqual(sum(a.shares(9).values()), 1)
        self.assertGreater(a.shares(9)["advice"], a.shares(0)["advice"])

    def test_a_lesson_shows_what_the_brain_saw_and_what_the_teacher_would_do(self):
        from research.brain import apprentice as a, net
        from research.teamplay import observe
        tape, play, s = self.tape, self.play, self.sheet
        with tempfile.TemporaryDirectory() as d:
            self.folder(d)
            shelf = a.Shelf(dict(advice=[d]))
            self.assertEqual(shelf.look(), dict(comments=0, advice=1, deeds=1))
            self.assertEqual(shelf.look(), dict(comments=0, advice=0, deeds=0))            # a file is read once
            x = shelf.batch("advice", 1, 121, mirror=0)         # the only window is the whole shift
            y = shelf.batch("deeds", 1, 121, mirror=0)
        T, past = 121, np.concatenate([play.b[-4:-1], tape["b"]])
        for side in (0, 1):
            for t in (0, 1, 2, 3, 50, 120):
                seen, roles = observe(tape["b"][t], past[t], tape["f"][t, 4:10], play.roles, side, t, 900)
                np.testing.assert_allclose(x.obs[t, side].numpy(), seen, atol=2e-3)
                np.testing.assert_array_equal(x.roles[side].numpy(), roles)
        seat = tape["commands"][:T, 0, :8]
        np.testing.assert_allclose(x.controls[:, 0, 0].numpy(), s["controls"][:, 0, 0], atol=1e-6)     # the advice
        self.assertGreater(np.abs(x.controls[:, 0, 0].numpy() - seat).max(), .5)
        played = net.encode(torch.from_numpy(seat))             # his last order is what was really played
        for q in (x, y):
            np.testing.assert_array_equal(q.last[1:, 0, 0].numpy(), played[:-1].numpy() + 1)
            self.assertFalse(q.last[0].any())
            self.assertIsNone(q.luck)                           # the mark is in the name already
        self.assertTrue(x.mask.all())
        self.assertLessEqual(set(x.who.unique().tolist()), {a.style("teacher"), a.style("good")})
        # the other lesson of the same shift: what our brain did, only in its own seat, and red has scored in the end
        np.testing.assert_allclose(y.controls[:, 0, 0].numpy(), seat, atol=1e-6)
        self.assertTrue(y.mask[:, 0, 0].all() and y.mask.sum() == T)
        self.assertEqual(int(y.who[-1, 0, 0]), net.WHO.index("Brain") + 3 * net.LUCK)
        self.assertEqual(int(y.who[-1, 1, 0]), net.WHO.index("Brain") + 1 * net.LUCK)
        self.assertGreater(float(y.ahead[-1, 0]), .9)

    def test_no_deeds_of_a_skater_who_lies_on_the_ice(self):
        from unittest import mock
        flag = self.sheet["flag"].copy()
        flag[50:70, 0, 3] = 1
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(self.sheet, flag=flag):
            self.folder(d)
            shelf = self.shelf(d)
            x = shelf.batch("deeds", 1, len(self.sheet["puck"]), mirror=0)
        self.assertEqual(np.flatnonzero(~x.mask[:, 0, 0].numpy()).tolist(), list(range(49, 70)))
        self.assertFalse(x.mask[:, 0, 1:].any() or x.mask[:, 1].any())          # nobody else played with our brain

    def test_a_mirrored_lesson_is_mirrored_in_everything(self):
        from research.brain import net
        with tempfile.TemporaryDirectory() as d:
            self.folder(d)
            shelf = self.shelf(d)
            one, two = shelf.batch("advice", 1, 121, mirror=0), shelf.batch("advice", 1, 121, mirror=1)
        o, k = net.mirror(one.obs, one.controls)
        torch.testing.assert_close(two.obs, o)
        torch.testing.assert_close(two.controls, k)
        back = net.decode(two.last[1:] - 1)                     # the last orders too
        torch.testing.assert_close(net.mirror(one.obs[1:], net.decode(one.last[1:] - 1))[1][..., :6], back[..., :6])

    def test_what_may_not_be_learned(self):
        from research.brain import apprentice as a
        for facts in (dict(start="D01"), dict(start="D02"), dict(pond=True), dict(smoke=True)):
            with tempfile.TemporaryDirectory() as d:
                self.folder(d, **facts)
                self.assertEqual(self.shelf(d).parts["advice"], [])
        for game, fine in (("G060", 1), ("G085", 0), ("G105", 0), ("G113", 0), (None, 0)):
            with tempfile.TemporaryDirectory() as d:
                self.folder(d, game=game, comment=True)
                self.assertEqual(a.Shelf(dict(comments=[d])).look()["comments"], fine, game)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "half.npz").write_bytes(b"PK\3\4 nothing")
            self.folder(d)
            shelf = self.shelf(d)
            self.assertEqual(len(shelf.parts["advice"]), 1)     # a broken file stops nobody
            for _ in range(a.REUSE["advice"]):
                self.assertIsNotNone(shelf.batch("advice", 1, 121))
            self.assertEqual(shelf.left("advice").sum(), 0)     # read often enough
            self.assertIsNone(shelf.batch("advice", 1, 121))
            self.assertIsNotNone(shelf.batch("advice", 1, 48, only=[0]))                   # looking is allowed
            again = self.shelf(d, read=shelf.remember())        # after a stop he knows it still
            self.assertEqual(again.left("advice").sum(), 0)
            again.recall({})
            self.assertGreater(again.left("advice").sum(), 0)
            self.assertIsNone(shelf.batch("deeds", 1, 300))     # no shift is so long
        s = {**self.sheet, "roles": np.array([1, 0, 0, 0, 3, 1, 1, 2, 2, 3])}
        with tempfile.TemporaryDirectory() as d:
            a.save(Path(d) / "x.npz", {**{k: s[k] for k in a.STATE}, "facts": np.array('{"start": "D03"}')})
            new = self.shelf(d).parts["advice"][0]["mask"]
        self.assertFalse(new[:, 0].any())                       # the house player teaches nobody to be alone
        self.assertTrue(new[:, 1].any())

    def test_link_answers_for_a_skater_who_is_alone(self):
        from phl_brains.ctu import openings
        from research.brain import apprentice as a, helper
        play = openings.schedule(["D03"], "2v1-g")[0]
        n, roles = 20, play.roles
        still = dict(f=np.repeat(play.f[-1:], n, 0), b=np.repeat(play.b[-1:], n, 0), spin=np.repeat(play.spin[None], n, 0), extra=np.zeros((n, 10, 12), "f4"))
        orders = np.zeros((n, 10, 12), "f4")
        told, busy, sides = a.teach(still, play, orders, np.zeros((n, 10), "i1"), 900)
        self.assertEqual((sides, helper.alone(roles)), ([1], [1]))
        self.assertGreater(np.abs(told[:, 5, :8]).max(), 0)
        told[:, 5], busy[:, 5] = 0, 0
        self.assertFalse(told.any() or busy.any())              # nobody else's line has changed
        self.assertEqual(a.teach(still, openings.schedule(["D03"], "2v2-g")[0], orders, np.zeros((n, 10), "i1"), 900)[2], [])
        told, _, sides = a.teach(still, openings.schedule(["D03"], "1v0-g")[0], orders, np.zeros((n, 10), "i1"), 900)       # nobody else on the ice
        self.assertEqual((sides, bool(told[:, 0].any()), bool(told[:, 1:].any())), ([0], True, False))

    def test_a_night_keeps_to_the_way_that_it_began_with(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest import mock
        from research.brain import apprentice as a, bar, exam, tonight
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, redirect_stdout(StringIO()):     # on Windows logs/first.txt is still open then
            old, new = Path(d) / "night", Path(d) / "night-2"
            for k, r in ((1, 1), (27, 2), (60, 3)):
                (old / "shifts").mkdir(parents=True, exist_ok=True), new.mkdir(exist_ok=True)
                tonight.write(old / "shifts" / f"{k:04d}.json", dict(round=r))
            was = SimpleNamespace(folder=old, tonight=Path(d) / "tonight", numb=.75, rest=.5, skip=0)
            now = SimpleNamespace(folder=new, tonight=old, numb=.75, rest=.5, skip=0)
            a.beginning(was), a.beginning(now)
            self.assertEqual((was.numb, was.rest, was.skip), (0, 0, 0))     # a folder from before the hidden stick goes on as it began
            self.assertEqual((now.numb, now.rest, now.skip), (.75, .5, 3))  # a new night begins with it, behind the openings of the old one
            now.numb, now.rest = 0, 1
            a.beginning(now)
            self.assertEqual((now.numb, now.rest, now.skip), (.75, .5, 3))
            (new / "start.json").write_bytes(b"")               # a power cut in the first seconds
            a.beginning(now)
            self.assertEqual((now.numb, now.rest, now.skip), (.75, .5, 3))
            third = SimpleNamespace(folder=Path(d) / "night-3", tonight=new, numb=.75, rest=.5, skip=0)
            third.folder.mkdir()
            a.beginning(third)
            self.assertEqual(third.skip, 3)
            (old / "bar").mkdir()                               # the yardstick of the last night, when it is complete
            for many in (len(bar.plan()) - 1, len(bar.plan())):
                with mock.patch.object(exam, "marks", lambda path: many * [0]):
                    self.assertEqual(a.yardstick(now).parent, old if many == 48 else new)
            with redirect_stdout(StringIO()) as said:           # a typing error does not begin a brain from nothing
                self.assertEqual(a.main(["--folder", str(Path(d) / "night-4"), "--tonight", str(Path(d) / "nite"), "--pond", "--limit-minutes", "1"]), 1)
            self.assertIn("NOTHING WAS STARTED. There is no brain in --tonight nite", said.getvalue())
            new = SimpleNamespace(folder=Path(d) / "night-3", of=2, warm=5, first=45)
            self.assertIn("Nobody plays yet, he learns first: 5 minutes", a.life(new))
        names = [SimpleNamespace(folder=Path(x)) for x in ("local/night", "local/night-2")]
        self.assertEqual([(a.label(q), a.home(q).name) for q in names], [("night-1", "night-1-brain.npz"), ("night-2", "night-2-brain.npz")])

    def test_a_man_alone_has_to_get_to_a_puck(self):
        from research.brain import apprentice as a
        start = a.deck(SimpleNamespace(pond=False))
        alone = [start("1v0", j) for j in range(20)]
        self.assertEqual(len({p.id for p in alone}), 20)
        self.assertTrue(all(p.solo and p.kind in a.LOOSE for p in alone))
        duels = [start("1v1", j) for j in range(40)]
        self.assertEqual(len({p.id for p in duels[1::2]}), 20)
        self.assertTrue(all(p.kind in a.LOOSE for p in duels[1::2]))
        self.assertFalse(all(p.kind in a.LOOSE for p in duels[::2]))
        free = [start(name, j, True) for name in dict.fromkeys(a.CYCLE) for j in range(4)]
        self.assertEqual({p.kind for p in free if not p.solo}, {"road"})
        self.assertFalse(any(p.id.startswith("EXAM") for p in free + alone + duels))

    def test_how_he_comes_to_a_loose_puck(self):
        from research.brain import helper
        T, seats = 60, np.array([[True] + 3 * [False], 4 * [False]])
        for high in (0., 1.2):
            s = dict(puck=np.zeros((T, 6), "f4"), body=np.zeros((T, 10, 13), "f4"), flag=np.zeros((T, 10, 7), "f4"), roles=np.array([1, 0, 0, 0, 3, 1, 0, 0, 0, 3]))
            s["body"][:, 0, 1] = np.minimum(np.linspace(-9, 3, T), -.5)     # he skates to the puck and stops half a metre before it
            s["body"][:, 0, 5], s["body"][:, 5, 1], s["body"][:, [4, 9], 1] = 1, 20, (-38, 38)
            s["body"][:, 0, 7:10] = s["body"][:, 0, [0, 6, 1]] + [0, high, .5]
            s["body"][:, 5, 9], s["body"][:, [4, 9], 9] = 20, (-38, 38)
            self.assertEqual(helper.arrivals(s, seats), [1, int(not high), int(high > 0)])
            s["body"][:, 5, 1] = 4                              # a rival is near
            self.assertEqual(helper.arrivals(s, seats), [0, 0, 0])

    def test_one_key_held_for_ever(self):
        from research.brain import apprentice as a
        T = 40
        s = dict(controls=np.zeros((T, 2, 4, 8), "f4"), played=np.zeros((T, 2, 4, 8), "f4"), mask=np.zeros((T, 2, 4), bool), gave=np.zeros((T, 2, 4), "i1"), body=np.zeros((T, 10, 13), "f4"), puck=np.zeros((T, 6), "f4"))
        s["mask"][:, 0, 0] = True
        s["controls"][:30, 0, 0, 1] = 1                         # the teacher skates ahead for 30 decisions of 40
        s["played"][:20, 0, 0, 1] = 1                           # we do for 20
        s["puck"][10:, 0] = 9                                   # and the puck is near in the first ten
        row = a.compare(s, np.array([[True] * 4, [False] * 4]))
        self.assertEqual((row["same"], [max(q.values()) for q in row["held"]], row["keys"]), ([[20, 30], [10, 10]], [20, 10], .75))

    def test_the_brain_learns_from_it(self):
        from research.brain import learn, net
        with tempfile.TemporaryDirectory() as d:
            self.folder(d)
            shelf = self.shelf(d)
            lessons = [shelf.batch(kind, 2, 16) for kind in ("advice", "deeds")]
        torch.manual_seed(0)
        brain = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16)
        step, first = torch.optim.Adam(brain.parameters(), 3e-3), None
        for _ in range(12):
            value = sum(learn.loss(brain, x)[0] for x in lessons)
            first = first or float(value.detach())
            step.zero_grad()
            value.backward()
            step.step()
        self.assertLess(float(value.detach()), .9 * first)

    def test_the_process_that_learns(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from research.brain import apprentice as a, net, tonight
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()) as said:
            place = Path(d) / "x-smoke"
            (place / "advice").mkdir(parents=True)
            self.folder(place / "advice", smoke=True)
            line = ["--smoke", "--folder", str(place), "--tonight", str(Path(d) / "nothing"), "--part", "learn", "--minutes", "0.05"]
            self.assertEqual(a.main(line), 0)
            first = tonight.read(place / "verdict.json")
            self.assertEqual(a.main(line), 0)                   # the same line goes on
            for name in ("newest.npz", "best.npz"):
                self.assertEqual(net.load(place / name).style, a.style("teacher"))
        self.assertGreater(first["last"], 0)
        self.assertIn(f"has learned {first['last']} steps", said.getvalue())
        self.assertIn("deeds", said.getvalue())
        self.assertEqual(said.getvalue().count("new ones, before he learns"), 1)        # what he has read before the stop is not new after it

    def test_a_new_night_begins_with_the_brain_of_the_last_one(self):
        """Trap A and B of CLAUDE-COACH: no counts and no best state from the older folder, and nothing is written into it."""
        import re
        from contextlib import redirect_stdout
        from hashlib import sha256
        from io import StringIO
        from research.brain import apprentice as a
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()) as said:
            old, new = Path(d) / "x-smoke", Path(d) / "y-smoke"
            for place in (old / "advice", new / "advice", Path(d) / "tonight" / "answers"):
                place.mkdir(parents=True)
                self.folder(place, smoke=True)
            part = ["--part", "learn", "--minutes", "0.05"]
            self.assertEqual(a.main(["--smoke", "--folder", str(old), "--tonight", str(Path(d) / "nothing"), "--numb", "0", *part]), 0)
            now = json.loads(torch.load(old / "brain" / "state.pt", weights_only=True)["now"])
            self.assertEqual(set(now["shelf"]["advice"]), {"advice/0001"})
            self.assertNotIn("blind", now)
            now.update(best=dict(step=1, people=1e-6, advice=None), goal=1e-9)          # a best state that no later one ever reaches
            state = torch.load(old / "brain" / "state.pt", weights_only=True)
            torch.save({**state, "now": json.dumps(now)}, old / "brain" / "state.pt")
            code = lambda: {p: sha256(p.read_bytes()).hexdigest() for p in old.rglob("*") if p.is_file()}
            before, said_before = code(), len(said.getvalue())
            line = ["--folder", str(new), "--tonight", str(old), "--pond", "--lessons", "toy", "--device", "cpu", "--windows", "2", "--length", "16", "--every", "2", "--warm", "3", "--rest", ".5", *part]
            self.assertEqual(a.main(line), 0)
            first = json.loads(torch.load(new / "brain" / "state.pt", weights_only=True)["now"])
            self.assertEqual(a.main(line), 0)
            told = said.getvalue()[said_before:]
            self.assertEqual(code(), before)
            self.assertIn("In 50% of these lessons the hidden blade seems to be at rest", told)
            self.assertIn(f"The brain has learned {now['step']} steps. It is the last brain of x-smoke. It learns", told)
            self.assertTrue((new / "newest.npz").exists())
            # when its best brain played the exam and went home, the next night goes on with that one
            state = torch.load(old / "brain" / "state.pt", weights_only=True)
            torch.save({**state, "now": json.dumps({**now, "step": 7007})}, old / "brain" / "best.pt")
            (old / "best.npz").write_bytes((old / "newest.npz").read_bytes())
            for word, step in (("best", 7007), ("last", now["step"])):
                (old / "verdict.json").write_text(json.dumps(dict(last=now["step"], best=7007, worse=True, exam=word)))
                self.assertEqual(a.main([x.replace("y-smoke", f"{word}-smoke") for x in line]), 0)
                self.assertIn(f"The brain has learned {step} steps. It is the {word} brain of x-smoke. It learns 3 min", said.getvalue())
                self.assertEqual(json.loads((Path(d) / f"{word}-smoke" / "brain" / "came.json").read_text())["step"], step)
        self.assertEqual(set(first["shelf"]["advice"]), {"x-smoke-advice/0001", "tonight-answers/0001", "advice/0001"})
        self.assertEqual((first["goal"], first.get("back", 0)), (1.5e-4, 0))
        self.assertGreater(first["best"]["people"], .1)
        wait = [float(x) for x in re.findall(r"It learns (\d+) min before it plays", told)]
        self.assertEqual(wait, [3, 3], told)
        self.assertGreaterEqual(first["blind"], now["spent"])

    @unittest.skipUnless(torch and weights(), "The house weights are not installed")
    def paper(self):
        """A game of paper: research.teamplay.play and the real house player as in the night, only the physics are missing."""
        from contextlib import ExitStack
        from types import SimpleNamespace as Some
        from unittest import mock
        from phl_brains.ctu import install, runner, series
        from tests.test_pass_across import Paper

        class Rink(Paper):
            pack = runner.Ice.pack

            def __init__(self, runtime, version, out):
                super().__init__()
                self.out = Path(out)

            def __enter__(self):
                self.out.mkdir(parents=True, exist_ok=False)        # as the real one: the folder must be new
                return self

            def __exit__(self, *error):
                self.proof = dict(ticks=self.total - 55)

        both = ExitStack()
        for one in (mock.patch.object(runner, "Ice", Rink), mock.patch.object(series, "cached_version", lambda build: Some(ctu="x")),
                    mock.patch.object(install, "installed", lambda version: ("nowhere", None))):
            both.enter_context(one)
        return both

    def always_swinging(self):
        """The house player has a shot in mind in every seat from the sixth to the seventeenth decision, and says so."""
        from unittest import mock
        from research.brain import house
        step = house.Ear.step

        def shoots(ear, frame):
            u = step(ear, frame)
            t = len(ear.busy) - 1
            ear.busy[-1] = np.full(10, 6 if 5 <= t < 17 else 0, "i1")
            ear.sent = [5 if t >= 5 else -1] * 2
            return u
        return mock.patch.object(house.Ear, "step", shoots)

    def test_the_duet_in_a_rink_of_paper(self):
        """Every start with the teacher's help and without it, and nobody can take a helped shift for the brain's own."""
        from collections import Counter
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest import mock
        from zipfile import ZipFile
        from research.brain import duet, exam, net
        order = duet.plan()
        self.assertEqual(sorted(order), sorted(exam.plan()))
        half = Counter(s[0] for s in order[:28])                    # what is there after a stop is a fair part of the whole
        self.assertTrue(all(abs(half[name] - n) <= 1 for name, n in exam.GAMES), half)
        shifts = [("2v2", "D03", 0), ("4v1", "D01", 1)]             # in the second one our brain is a man alone. Here he is helped too
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, self.paper(), self.always_swinging(), redirect_stdout(StringIO()) as said, \
                mock.patch.object(duet, "plan", lambda: shifts):
            out, line = Path(d) / "duet-1", [str(Path(d) / "duet-1"), "--night", d, "--seconds", "1"]
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(d) / "run-brain.npz")
            self.assertEqual(duet.main(line), 0, said.getvalue())
            for place, way in (("with-help", "WITH HELP"), ("alone", "alone")):
                rows = exam.marks(out / place)
                self.assertEqual([(r["lineup"], r["side"], r["frames"], r["way"]["name"], r["way"]["numb"]) for r in rows], [("4v1", 1, 30, way, True), ("2v2", 0, 30, way, True)])
                self.assertTrue(all(r["brain"].startswith(way + " ") for r in rows))
                for r, men in zip(rows, (1, 2)):
                    with np.load(out / place / r["folder"] / "sheet.npz") as z:
                        gave, facts = z["gave"], json.loads(str(z["facts"]))
                    helped = np.zeros((30, 4), "i1")
                    helped[5:17, :men] = way == "WITH HELP"         # from his first order for a shot to the last one, and never else
                    np.testing.assert_array_equal(gave, helped)
                    self.assertEqual(facts["way"], way)
            before = sorted(p.name for p in out.rglob("*"))
            self.assertEqual(duet.main(line), 0)                    # the same line once more plays nothing again
            self.assertEqual(sorted(p.name for p in out.rglob("*")), before)
            with ZipFile(out / "duet-1.zip") as z:
                self.assertEqual(sorted(z.namelist()), sorted(["table.txt", *(f"{place}/{name}{end}" for place in ("with-help", "alone") for name in ("2v2-D03-red", "4v1-D01-blue") for end in (".json", "-1.npz"))]))
                told = z.read("table.txt").decode()
        self.assertIn("2 of 56 starts of the exam, each WITH HELP and alone\n", told)
        self.assertIn("WITH HELP: he gave 40.0% of the orders in our seats, 3 times for a shot or a pass and 0 times for a free road", told)
        self.assertTrue(all("WITH HELP" in x for x in said.getvalue().splitlines() if "finishes" in x or "with-help" in x))

    def test_a_shift_of_the_night_with_a_rink_of_paper(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from research.brain import apprentice as a, net, tonight

        with tempfile.TemporaryDirectory() as d, self.paper(), redirect_stdout(StringIO()) as said:
            place = Path(d) / "night"
            for name in ("rounds", "shifts", "advice"):
                (place / name).mkdir(parents=True)
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), place / "newest.npz")
            line = ["--folder", str(place), "--part", "play", "--seconds", "1", "--shifts", "4", "--turn", "0", "--games", "1"]
            self.assertEqual(a.main(line), 0, said.getvalue())
            rows = [tonight.read(place / "shifts" / f"{k:04d}.json") for k in range(1, 5)]
            shelf = self.shelf(place / "advice")
        self.assertEqual([(r["way"], r["frames"], r["pond"]) for r in rows], [("teacher", 30, False), ("good", 30, False)] * 2)
        self.assertEqual(rows[0]["start"], rows[1]["start"])
        self.assertNotIn("EXAM", "".join(r["start"] for r in rows))
        self.assertTrue(all(0 <= r["keys"] <= 1 and r["took"] > 0 for r in rows))
        self.assertEqual(len(shelf.names["advice"]), 4, said.getvalue())
        self.assertEqual([r["helped"] for r in rows], [a.helped(k) for k in range(4)])
        self.assertTrue(all(np.array(r["big"]).shape == (2, 2) for r in rows))

    def test_who_gets_help(self):
        from research.brain import apprentice as a
        shifts = [(*a.plan(k), a.helped(k), k // 2 % a.CONTROL == a.CONTROL - 1) for k in range(416)]
        self.assertFalse(any(h and old for *_, h, old in shifts))
        for x, y in zip(shifts[::2], shifts[1::2]):             # one of the two shifts of an opening, or none in the control
            self.assertEqual(x[4] + y[4], 0 if x[5] else 1)
        for what in (0, 2, 3):                                  # line-ups, places and ways to play: about half of each
            for value in {s[what] for s in shifts}:
                part = [s[4] for s in shifts if s[what] == value]
                self.assertTrue(.3 < sum(part) / len(part) < .6, (value, sum(part), len(part)))

    def test_the_teacher_finishes_what_he_begins(self):
        """2v2 and more, in the match code of the night. He gives twelve orders in a row in every seat of ours, and nobody else's change."""
        from contextlib import redirect_stdout
        from io import StringIO
        from phl_brains.ctu import openings
        from research.brain import apprentice as a, helper, house, net
        from research.brain.player import factory
        brain = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16)
        with tempfile.TemporaryDirectory() as d, self.paper(), self.always_swinging(), house.listening(), redirect_stdout(StringIO()):
            from research.teamplay.play import leg
            for name, lone in (("2v2-g", False), ("4v1-g", True)):
                make, said = factory(brain, **a.NIGHT), []
                agents = [make(), make()]
                for q in agents:
                    q.step = lambda obs, roles, q=q, step=q.step: said.append(step(obs, roles)) or said[-1]
                play, out = openings.schedule(["D03"], name)[0], Path(d) / name
                with helper.lent() as hooks:
                    leg(out, play, 1, *agents)
                with np.load(out / "tape.npz") as z:
                    tape = {q: z[q] for q in ("f", "b", "spin", "extra", "commands")}
                with np.load(out / "house.npz") as z:
                    orders, busy = z["orders"], z["busy"]
                gave = np.stack(hooks[-1].gave)
                ours = [i for i in (0, 1, 2, 3, 5, 6, 7, 8) if play.roles[i]]
                free = [i for i in ours if not (lone and i == 5)]
                self.assertEqual(sorted(set(np.flatnonzero(gave.any(0)))), free)            # a man alone is never helped
                self.assertTrue((gave[5:17][:, free] == 1).all() and not gave[:5].any() and not gave[17:].any())
                own = np.concatenate([np.stack(said[::2]), np.stack(said[1::2])], 1)        # what our brain said, red then blue
                for k, i in enumerate((0, 1, 2, 3, 5, 6, 7, 8)):
                    if play.roles[i]:
                        his = gave[:, i] > 0
                        np.testing.assert_allclose(tape["commands"][his, i, :8], orders[his, i, :8], atol=1e-6)
                        np.testing.assert_allclose(tape["commands"][~his, i, :8], own[~his, k], atol=1e-6)
                seats = np.isin(np.array(house.SEATS), free)
                for commands, whole in ((tape["commands"], len(free)), (np.where(gave[..., None] > 0, tape["commands"] + 30, tape["commands"]), 0)):
                    tape["extra"][1:, :, :2] = commands[..., 6:8]                            # in the game a stick goes where it is told
                    lesson = house.sheet(dict(tape, commands=commands), play, orders, busy, 0, 30)
                    self.assertEqual(helper.swings(lesson, seats), [len(free), whole])
                    self.assertTrue((lesson["mask"][5:17][:, seats] == bool(whole)).all())       # all twelve words are a lesson or none, the first ones too
                last = agents[0].memory[0, 0, brain.cells:brain.cells + 4] - 1               # he remembers what was given
                self.assertEqual(last.long().tolist(), net.encode(torch.from_numpy(tape["commands"][-1, :1, :8].copy()))[0].tolist())

    def test_he_remembers_the_order_that_the_teacher_gave(self):
        """The four numbers of his last order change, his thoughts and how long he still feels his stick do not."""
        from research.brain import apprentice as a, helper, net
        from research.brain.player import factory
        brain, rng, order = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), np.random.default_rng(0), np.array([1, 0, 1, 0, 0, -30, 40, 10], "f4")
        agent, hook, obs, roles = factory(brain, **a.NIGHT)(), object.__new__(helper.Helping), rng.normal(size=(4, 152)).astype("f4"), np.array([1, 1, 2, 2])
        agent.step(obs, roles)
        with torch.inference_mode():
            agent.memory[0, :, brain.cells + 4:] = 7
        before, hook.controllers = agent.memory.clone(), [None, agent]
        hook.tell(7, order)
        changed = agent.memory != before
        self.assertEqual(agent.memory[0, 2, brain.cells:brain.cells + 4].tolist(), (net.encode(torch.from_numpy(order)[None])[0] + 1).tolist())
        changed[0, 2, brain.cells:brain.cells + 4] = False
        self.assertFalse(changed.any())
        self.assertEqual(agent.step(obs, roles).shape, (4, 8))

    def test_no_exam_and_no_yardstick_gets_help(self):
        """The same shot in his mind, but in an exam and in the shifts without help every order in our seats is our own."""
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest import mock
        from research.brain import apprentice as a, bar, exam, helper, net, tonight
        from research.brain.player import Player
        from research.teamplay import Shift, play as stage
        step = Player.step
        with tempfile.TemporaryDirectory() as d, self.paper(), self.always_swinging(), redirect_stdout(StringIO()) as text:
            place, said = Path(d) / "night", []
            for name in ("rounds", "shifts", "advice"):
                (place / name).mkdir(parents=True)
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), place / "newest.npz")
            with mock.patch.object(Player, "step", lambda q, *x: said.append(step(q, *x)) or said[-1]):
                line = ["--folder", str(place), "--part", "play", "--seconds", "1", "--shifts", "4", "--turn", "0", "--games", "1"]
                self.assertEqual(a.main(line), 0, text.getvalue())
                rows = [tonight.read(place / "shifts" / f"{k:04d}.json") for k in range(1, 5)]
                self.assertEqual([r["given"][0] > 0 for r in rows], [r["helped"] for r in rows])        # only where it is planned
                self.assertIs(stage.Shift, Shift)                                                       # and nothing of it is left behind
                with mock.patch.object(helper, "Helping", side_effect=AssertionError("help in an exam")):
                    for way in ("calm", "odd"):
                        said.clear()
                        self.assertEqual(exam.play(place / f"exam-{way}", place / "newest.npz", [("2v2", "D01", 0), ("4v1", "D01", 1)], seconds=1, way=way), 2)
                        for j, shift in enumerate(sorted((place / f"exam-{way}").glob("*/tape.npz"), key=lambda p: p.stat().st_mtime_ns)):
                            side = 0 if "2v2" in shift.parent.name else 1
                            with np.load(shift) as z:
                                given = z["commands"][:, 5 * side:5 * side + 4, :8]
                            mine = np.stack(said[30 * j:30 * j + 30])
                            on = np.abs(mine).sum((0, 2)) > 0
                            np.testing.assert_allclose(given[:, on], mine[:, on], atol=1e-6)
                    self.assertEqual(bar.play(place / "bar", [("2v2", "D01", 0)], seconds=1), 1)

    def test_a_window_that_stands_still_stops_nobody(self):
        from threading import Event
        from research.brain import apprentice as a

        class Clicked:
            """The window of Windows while somebody marks text in it."""
            free, text = Event(), ""

            def write(self, text):
                self.free.wait(20)
                self.text += text

            def flush(self):
                pass

        window = Clicked()
        with tempfile.TemporaryDirectory() as d:
            voice = a.Voice(window, Path(d) / "logs" / "first.txt")
            for k in range(500):
                print("line", k, file=voice, flush=True)
            self.assertFalse(voice.done(.1))
            self.assertIn("line 499", (Path(d) / "logs" / "first.txt").read_text(encoding="utf-8"))
            window.free.set()
            self.assertTrue(voice.done(20))
            voice.file.close()
        self.assertEqual(window.text.count("line"), 500)

    def test_a_broken_file_does_not_cost_the_package(self):
        import zipfile
        from research.brain import apprentice as a, tonight
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "night"
            for name in ("rounds", "shifts", "advice", "logs", "exam-0/4v1-D01-red-1", "bar"):
                (here / name).mkdir(parents=True)
            (here / "rounds" / "round-001.json").write_text('{"lines": [', encoding="utf-8")
            (here / "exam-0" / "4v1-D01-red-1" / "tape.npz").write_bytes(b"PK half a file")
            (here / "logs" / "learn.txt").write_text("12:00 fine", encoding="utf-8")
            (here / "night-1-brain.npz").write_bytes(b"a brain")
            tonight.write(here / "verdict.json", dict(last=5))
            self.assertEqual(a.pack(SimpleNamespace(folder=here, shown="local/night", pond=True, smoke=True, lessons_shown="toy")), 0)
            with zipfile.ZipFile(here / "night-1.zip") as z:
                self.assertEqual(set(z.namelist()), {"logs/learn.txt", "verdict.json", "night-1-brain.npz", "SUMMARY.md"})
            told = (here / "SUMMARY.md").read_text(encoding="utf-8")
        self.assertIn("Left out: 2, rounds/round-001.json JSONDecodeError", told)

    def test_a_name_with_other_letters_in_a_log(self):
        import json, os
        from unittest import mock
        from research.brain import tonight
        with mock.patch.dict(os.environ, dict(USERNAME="J\u00f6rg M\u00fcller")):
            names = tonight.secrets()
        for text in ("J\u00f6rg M\u00fcller", "in /data/J\u00f6rg M\u00fcller/x"):
            for raw in (text, json.dumps(dict(path=text))):
                self.assertNotIn("M", tonight.clean(raw, names).replace("SOMEBODY", ""))

    def test_the_exam_is_played_like_the_night(self):
        from research.brain import apprentice as a, exam
        self.assertEqual(a.draws(0), (a.CALM, a.OLD))
        self.assertEqual(exam.WAYS["calm"], a.CALM)
        now, control = a.draws(.9)                              # the control feels his stick, and nothing else is different
        self.assertEqual((now["hide"], bool(now["numb"]), control), (True, True, {**now, "numb": False}))
        self.assertEqual(sum(k % a.CONTROL == a.CONTROL - 1 for k in range(80)), 10)

    def test_turns_of_the_drive_key(self):
        from research.brain import apprentice as a
        orders = np.zeros((7, 10, 12), "f4")
        orders[:, 0, 1] = [1, 1, 0, -1, -1, 0, 1]               # twice right round, a pause does not hide it
        orders[:, 6, 1] = [1, 1, 0, 1, 0, 0, 1]
        orders[:, 4, 1] = [1, -1, 1, -1, 1, -1, 1]              # the goalie does not count
        self.assertEqual(a.turns(orders), [2, 0])

    def test_what_came_of_a_moment(self):
        from research.brain import apprentice as a
        s = dict(puck=np.zeros((90, 6), "f4"), body=np.zeros((90, 10, 13), "f4"), flag=np.zeros((90, 10, 7), "f4"), roles=np.array([1, 0, 0, 0, 3, 1, 0, 0, 0, 3]))
        after, worth = a.ending(s, -1)
        self.assertEqual(set(after), set(a.AFTER))
        self.assertTrue((after["goal"] == -1).all())
        self.assertAlmostEqual(float(after["goal_in"][-1]), 1 / 30, 5)
        self.assertTrue((after["later"][30:] == -2).all())      # the last two seconds: nobody knows
        self.assertEqual(worth, [0, 0])

    def test_a_round_gets_its_table_when_it_is_complete(self):
        from research.brain import apprentice as a, tonight
        team = dict(gf=0, shots=1, targets=1, transfers=2, controlTicks=300, keptMoves=0, chance=.1, jam=0)
        with tempfile.TemporaryDirectory() as d:
            what = SimpleNamespace(folder=Path(d), shifts=1000, deeds=True)
            (Path(d) / "shifts").mkdir(), (Path(d) / "rounds").mkdir()
            said = []
            for k in range(28):
                name, _, places, way = a.plan(k)
                tonight.write(Path(d) / "shifts" / f"{k + 1:04d}.json", dict(shift=k + 1, round=k // 26 + 1, lineup=name, ours=places, way=way, step=5, moments=10, keys=.5,
                              kind="road" if a.road(k) else "rush", near=3, stick=2., frames=900, old=k // 2 % 8 == 7, helped=a.helped(k), swings=[2, 2 * a.helped(k)], given=[24 * a.helped(k), 0], same=[[5, 10], [1, 5]], held=[{"121": 4, "4": 6}, {"121": 4, "4": 1}], loose=[[2, 1, 1], [3, 3, 0]], big=[[0, 2], [1, 1]],
                              road=k % 4 == 0 if a.road(k) else None, questions=[dict(go=[1, 3]), dict(go=[2, 2])], teams=[dict(team, gf=1, jam=a.men(dict(lineup=name), i) * (places in (c, "both")), turns=15 * a.men(dict(lineup=name), i))
                                                                                        for i, c in enumerate(("red", "blue"))]) if k != 7 else dict(shift=8, round=1, broken=True))
                a.rounds(what, said.append)
                self.assertEqual(len(said), 7 * int(k >= 25))   # each way to play, what he did by himself, his ways to the puck, free roads, with help, the way he draws his orders
            self.assertIn("round 1, step 5, played like the teacher: same keys as the teacher 40.0% (one key held for ever 53.3%), at the puck 20.0% (80.0%), away from it 50.0% (60.0%)", said[0])
            self.assertIn("stuck 2.0 s a minute for each skater (house player 0.0), 0.5 turns of his drive key a second (0.5)", said[0])
            self.assertIn("played in his own good way", said[1])
            self.assertRegex(said[2], r"BY HIMSELF, \d+ shifts without help: \d+ shots, \d+ passes in \d+ minutes. House player in the same shifts: \d+ shots, \d+ passes")
            self.assertRegex(said[3], r"he came to a loose puck (\d+) times, had it within half a second \d+ times, blade above 15 cm all the while \d+ times. The house player \d+ times, .* he went there in \d+ of \d+ cases, the house player in (\d+) of \2"
                                      r"\. With the puck on his blade he began a big swing 0 times, the teacher in his place \d+ times\. The house player \d+ times")
            self.assertRegex(said[4], r"from a free road to the net, 8 shifts of 10 s: he went there by himself in \d of 4, with the teacher in \d of 4\. By himself 4 shots, 8 passes, 4 goals there")
            self.assertRegex(said[5], r"with help, 1[12] shifts: the teacher began 2\d shots and passes in our seats, 2\d are whole lessons \(without help 0 of 1\d\)\. That is 100%: enough, 80% was wanted\. He gave")
            self.assertRegex(said[6], r"against the old way, \d+ and 2 shifts: same keys 50% against 50%, stuck 2.0 against 2.0 s")
            part = [tonight.read(p) for p in sorted((Path(d) / "shifts").glob("*.json"))][:26]
            part = [r for r in part if not r.get("broken")]
            before = a.table(part, "x")
            next(r for r in part if r["kind"] == "road" and not r["helped"])["teams"][0]["shots"] += 3        # nothing that happens after such a start flatters another line
            next(r for r in part if r["kind"] == "road" and not r["helped"])["teams"][1]["shots"] += 3
            self.assertEqual([k for k, (x, y) in enumerate(zip(before, a.table(part, "x"))) if x != y], [4])
            for begun, whole, word in ((9, 0, "too few to say anything"), (10, 4, r"UNDER 50%\. Please press Ctrl\+C"), (10, 6, r"That is 60%: 80% was wanted"), (4, 4, "enough")):
                one = [dict(next(r for r in part if r["helped"]), swings=[begun, whole])]
                self.assertRegex(a.table(one, "x")[-1], word)
            self.assertTrue((Path(d) / "rounds" / "round-001.json").exists())


if __name__ == "__main__":
    unittest.main()
