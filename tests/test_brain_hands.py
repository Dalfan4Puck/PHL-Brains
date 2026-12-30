"""Tests for research/brain/hands.py: all arms play the same starts in turn with the same dice, a stop costs nothing, and the rule chooses as it was written down."""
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
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None


def shift(targets=(0, 0), danger=(0., 0.), puck=(500, 300), side=0, number=1, who="x", lineup="2v1"):
    ours, theirs = (dict(gf=0, ga=0, shots=t, targets=t, transfers=0, controlTicks=c, jam=0., danger=d) for t, d, c in zip(targets, danger, puck))
    return dict(number=number, lineup=lineup, side=side, start=f"HANDS-{number}", who=who, seconds=30, game=True, frames=900, mine=ours, theirs=theirs, events=[])


@unittest.skipUnless(np, "NumPy is not installed")
class TheRule(unittest.TestCase):
    def arm(self, n=60, **more):
        return {k: shift(number=k, **more) for k in range(1, n + 1)}

    def few(self, times, **more):
        """60 empty shifts, and so many of them with these numbers."""
        return self.arm() | {k: shift(number=k, **more) for k in range(1, times + 1)}

    def test_shots_on_target_come_first(self):
        from research.brain import hands
        self.assertEqual(hands.judge(self.few(7, targets=(1, 0)), self.arm(), ("d", "c"))[0], 1)            # the limit for 60 starts is 6.2
        self.assertEqual(hands.judge(self.arm(), self.few(7, targets=(1, 0)), ("d", "c"))[0], -1)
        self.assertEqual(hands.judge(self.few(6, targets=(1, 0)), self.arm(), ("d", "c"))[0], 0)
        self.assertEqual(hands.judge(self.few(7, targets=(0, 1)), self.arm(), ("d", "c"))[0], -1)           # theirs count against us
        better, worse = self.few(7, targets=(1, 0), danger=(0., 1.)), self.arm()
        self.assertEqual(hands.judge(better, worse, ("d", "c"))[0], 1)                                      # and danger is not asked any more

    def test_then_danger_then_the_puck(self):
        from research.brain import hands
        choice, words = hands.judge(self.few(6, danger=(.2, 0.)), self.arm(), ("d", "c"))                   # 1.2 goals, the limit is 1.08
        self.assertEqual(choice, 1)
        self.assertIn("danger +1.2 (limit 1.1). d is chosen", words)
        self.assertEqual(hands.judge(self.few(5, danger=(.2, 0.)), self.arm(), ("d", "c"))[0], 0)
        self.assertEqual(hands.judge(self.arm(puck=(580, 300)), self.arm(), ("d", "c"))[0], 1)              # 48 s in 60 shifts, the limit is 42.6
        self.assertEqual(hands.judge(self.arm(puck=(560, 300)), self.arm(), ("d", "c"))[0], 0)

    def test_our_own_shooter_against_nobody(self):
        """The puck chooses nothing there, but it has a price."""
        from research.brain import hands
        self.assertEqual(hands.judge(self.arm(puck=(400, 300)), self.arm(), ("b", "a"))[0], 0)
        shoots = {k: shift(number=k, targets=(int(k < 10), 0), puck=(350, 300)) for k in range(1, 61)}      # 3 s a minute less
        self.assertEqual(hands.judge(shoots, self.arm(), ("b", "a"))[0], 1)
        shoots = {k: shift(number=k, targets=(int(k < 10), 0), puck=(290, 300)) for k in range(1, 61)}      # 4.2 s less
        choice, words = hands.judge(shoots, self.arm(), ("b", "a"))
        self.assertEqual(choice, 0)
        self.assertIn("4.2 s a minute shorter", words)

    def test_too_few_starts_choose_nothing(self):
        from research.brain import hands
        self.assertEqual(hands.judge(self.arm(39, targets=(3, 0)), self.arm(60), ("d", "c"))[0], 0)
        self.assertEqual(hands.judge(self.arm(40, targets=(3, 0)), self.arm(60), ("d", "c"))[0], 1)

    def test_danger_is_the_chance_by_distance(self):
        from research.brain import exam, hands
        puck = np.zeros((900, 6))
        puck[30, 2], puck[60, 2], puck[60, 0] = 30.26, -30.26, 0.
        events = [dict(tick=100, actor=2, onTarget=False), dict(tick=200, actor=6, onTarget=True), dict(tick=300, actor=1, event="release")]
        ten = round(float(exam.chance(10)), 4)
        self.assertEqual(hands.danger(events, puck, 0), [ten, ten])
        self.assertEqual(hands.danger(events[:1], puck, 0), [ten, 0.])
        self.assertEqual(hands.danger(events[:1], puck, 1), [0., ten])


@unittest.skipUnless(torch, "PyTorch is not installed")
class TheLoop(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(box.cleanup)
        self.box, self.order, self.broken = Path(box.name), [], set()
        self.starts = [(k, "2v1", k % 2, SimpleNamespace(id=f"HANDS-2v1-{k}", kind="rush")) for k in range(1, 5)]
        change = mock.patch("research.brain.house.sheet", self.sheet)
        change.start()
        self.addCleanup(change.stop)

    def leg(self, arm, goal=0):
        def play(where, opening, side, seconds, game, seed):
            self.order.append((arm, opening.id[-1]))
            self.assertEqual(str(seed), opening.id[-1])                 # the dice come from the number of the start
            if (arm, opening.id[-1]) in self.broken:
                raise RuntimeError("the game fell over")
            where.mkdir(parents=True)
            f = np.zeros((61, 12), "f4")
            np.savez(where / "tape.npz", f=f, b=np.zeros((61, 10, 48), "f4"), extra=np.zeros((60, 10, 2), "f4"), commands=np.zeros((60, 10, 12), "f4"))
            np.savez(where / "house.npz", orders=np.zeros((60, 10, 8), "f4"), busy=np.zeros((60, 10), "i1"))
            team = lambda s: dict(gf=0, ga=0, shots=int(arm == "b" and s == side), targets=0, transfers=0, controlTicks=100)
            return dict(frames=60, duration=60, goal=goal, roles=[1, 1, 0, 0, 3, 1, 0, 0, 0, 3], teams=[team(0), team(1)], events=[], callMsMedianP95Max=[1, 2, 3])
        return play

    def sheet(self, tape, *_):
        return dict(puck=tape["f"][1:, 4:10])

    def go(self, arms="ab", said=None, **more):
        from research.brain import hands
        return hands.play(self.box / "begin-1", {q: (f"{q} brain", self.leg(q)) for q in arms}, starts=self.starts, seconds=2, game=False, say=(said if said is not None else []).append, **more)

    def test_every_start_with_both_arms_and_the_next_one_the_other_way_round(self):
        from research.brain import hands
        said = []
        self.assertTrue(self.go(said=said))
        self.assertEqual(self.order, [("a", "1"), ("b", "1"), ("b", "2"), ("a", "2"), ("a", "3"), ("b", "3"), ("b", "4"), ("a", "4")])
        self.assertTrue(any(q.startswith("SUMMARY READY") for q in said))
        self.assertTrue(self.go())                                  # nothing is played twice
        self.assertEqual(len(self.order), 8)
        (self.box / "begin-1" / "a" / "003.npz").unlink()           # a mark without its states does not count
        self.go()
        self.assertEqual(self.order[8:], [("a", "3")])
        with redirect_stdout(StringIO()) as out:
            hands.main(["table", str(self.box / "begin-1")])
        self.assertIn("4 starts that all of a, b have played", out.getvalue())
        self.assertIn("IN OUR POND", out.getvalue())
        self.assertRegex(out.getvalue(), r"b with our own shooter +4 +0-0 +4-0 ")
        self.assertIn("b against a: 4 starts played by both, 40 are needed", out.getvalue())
        self.assertTrue(hands.pack(self.box / "begin-1").exists())

    def test_a_broken_shift_gets_a_second_chance_and_three_in_a_row_stop(self):
        self.broken = {("a", "2")}
        said = []
        self.assertTrue(self.go(said=said))
        self.assertEqual(self.order.count(("a", "2")), 2)
        self.assertEqual(sorted(p.name for p in (self.box / "begin-1" / "a").glob("*.json")), ["001.json", "003.json", "004.json"])
        self.broken = {(q, str(k)) for q in "cd" for k in range(1, 5)}
        self.assertFalse(self.go("cd", said))
        self.assertIn("THREE SHIFTS IN A ROW", said[-1])

    def test_no_start_begins_without_time_for_both(self):
        said = []
        self.assertFalse(self.go(said=said, minutes=1e-9))
        self.assertIn("The time is over", said[-1])

    def test_one_version_of_each_arm_and_one_list(self):
        from research.brain import hands
        self.go()
        with self.assertRaises(SystemExit):
            hands.play(self.box / "begin-1", {"a": ("another brain", self.leg("a"))}, starts=self.starts, seconds=2, game=False, say=lambda _: None)
        self.starts = [(1, "2v1", 0, SimpleNamespace(id="HANDS-other-1", kind="rush"))]
        hands.play(self.box / "duet-2", {"c": ("c", self.leg("c"))}, starts=self.starts, seconds=2, game=False, say=lambda _: None)
        with self.assertRaises(SystemExit):
            hands.lines([self.box / "begin-1", self.box / "duet-2"])

    def test_who_gave_the_orders_stands_beside_the_states(self):
        from research.brain import hands
        marks, leg = np.zeros((60, 4), "i1"), self.leg("d")
        marks[10:22, 1] = 1
        hands.play(self.box / "duet-2", {"d": ("read", lambda *a: leg(*a) | dict(gave=marks))}, starts=self.starts[:1], seconds=2, game=False, say=lambda _: None)
        with np.load(self.box / "duet-2" / "d" / "001.npz") as z:
            np.testing.assert_array_equal(z["gave"], marks)
        self.assertEqual(json.loads((self.box / "duet-2" / "d" / "001.json").read_text(encoding="utf-8"))["gave"], [12, 0])
        said = []
        hands.play(self.box / "wrong", {"d": ("read", lambda *a: leg(*a) | dict(gave=marks.T))}, starts=self.starts[:1], seconds=2, game=False, say=said.append)
        self.assertIn("not a row of our four seats", "".join(said))

    def test_a_mark_of_another_loop_gets_its_danger(self):
        from research.brain import exam, hands
        folder = self.box / "duet-2" / "d"
        folder.mkdir(parents=True)
        m = shift(who="read")
        del m["mine"]["danger"], m["theirs"]["danger"]
        m["events"] = [dict(tick=100, actor=0, onTarget=True)]
        (folder / "001.json").write_text(json.dumps(m), encoding="utf-8")
        puck = np.zeros((900, 6), "f4")
        puck[30, 2] = 30.26
        np.savez(folder / "001.npz", puck=puck)
        self.assertAlmostEqual(hands.marks([self.box / "duet-2"])["d"][1]["mine"]["danger"], float(exam.chance(10)), places=3)


@unittest.skipUnless(torch, "PyTorch is not installed")
class OurOwnArms(unittest.TestCase):
    def test_one_shift_of_the_list_in_our_pond(self):
        """The same number gives the same dice: alone and with the shooter are one shift until he shoots, and HELPED is the same brain."""
        from research.brain import hands, net
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as box, redirect_stdout(StringIO()) as out:
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(box) / "new-brain.npz")
            for _ in range(2):                                      # the second time it finds everything
                self.assertEqual(hands.run(Path(box) / "begin-1", Path(box) / "new-brain.npz", "abc", n=1, seconds=1, game=False), 0)
            self.assertEqual(out.getvalue().count(" played in "), 3)
            here = hands.marks([Path(box) / "begin-1"])
            self.assertEqual([here[q][1]["who"].rsplit(" ", 1)[0] for q in "abc"], [hands.ARMS[q] for q in "abc"])
            puck = {}
            for q in "abc":
                with np.load(Path(box) / "begin-1" / q / "001.npz", allow_pickle=False) as z:
                    puck[q] = z["puck"]
                    self.assertEqual(z["gave"].shape, (30, 4))
            np.testing.assert_array_equal(puck["a"], puck["c"])
            if not here["b"][1]["began"]:
                np.testing.assert_array_equal(puck["a"], puck["b"])


if __name__ == "__main__":
    unittest.main()
