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
        self.assertEqual(len({(name, places) for name, _, places, _ in shifts}), 30)       # ten line-ups, red, blue and both
        self.assertEqual({name for name, *_ in shifts}, {"1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5"})
        for name in a.CYCLE:                                    # every opening of a line-up in turn, none left out
            here = [j for x, j, _, _ in shifts[::2] if x == name]
            self.assertEqual(here, list(range(len(here))))
        self.assertTrue(all(sum(p == "both" for _, _, p, _ in shifts[r:r + 26:2]) in (4, 5) for r in (0, 26, 52)))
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
        from research.brain import apprentice as a
        play = openings.schedule(["D03"], "2v1-g")[0]
        n, roles = 20, play.roles
        still = dict(f=np.repeat(play.f[-1:], n, 0), b=np.repeat(play.b[-1:], n, 0), spin=np.repeat(play.spin[None], n, 0), extra=np.zeros((n, 10, 12), "f4"))
        orders = np.zeros((n, 10, 12), "f4")
        told, busy, sides = a.teach(still, play, orders, np.zeros((n, 10), "i1"), 900)
        self.assertEqual((sides, a.alone(roles)), ([1], [1]))
        self.assertGreater(np.abs(told[:, 5, :8]).max(), 0)
        told[:, 5], busy[:, 5] = 0, 0
        self.assertFalse(told.any() or busy.any())              # nobody else's line has changed
        self.assertEqual(a.teach(still, openings.schedule(["D03"], "2v2-g")[0], orders, np.zeros((n, 10), "i1"), 900)[2], [])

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

    @unittest.skipUnless(torch and weights(), "The house weights are not installed")
    def test_a_shift_of_the_night_with_a_rink_of_paper(self):
        """The process of the night as it is, with research.teamplay.play and the real house player. Only the game itself is missing."""
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace as Some
        from unittest import mock
        from phl_brains.ctu import install, runner, series
        from research.brain import apprentice as a, net, tonight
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

        with tempfile.TemporaryDirectory() as d, mock.patch.object(runner, "Ice", Rink), mock.patch.object(series, "cached_version", lambda build: Some(ctu="x")), \
                mock.patch.object(install, "installed", lambda version: ("nowhere", None)), redirect_stdout(StringIO()) as said:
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
        self.assertEqual(exam.WAYS["calm"], a.NIGHT)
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
                              near=3, stick=2., frames=900, old=k // 2 % 8 == 7, teams=[dict(team, gf=1, jam=a.men(dict(lineup=name), i) * (places in (c, "both")), turns=15 * a.men(dict(lineup=name), i))
                                                                                        for i, c in enumerate(("red", "blue"))]) if k != 7 else dict(shift=8, round=1, broken=True))
                a.rounds(what, said.append)
                self.assertEqual(len(said), 3 * int(k >= 25))   # one line for each way to play, one for the way he draws his orders
            self.assertIn("round 1, step 5, played like the teacher: same keys as the teacher 50%", said[0])
            self.assertIn("stuck 2.0 s a minute for each skater (house player 0.0), 0.5 turns of his drive key a second (0.5)", said[0])
            self.assertIn("played in his own good way", said[1])
            self.assertIn("against the old way, 23 and 2 shifts: same keys 50% against 50%, stuck 2.0 against 2.0 s", said[2])
            self.assertTrue((Path(d) / "rounds" / "round-001.json").exists())


if __name__ == "__main__":
    unittest.main()
