"""The exam of 100 shifts: one plan for all brains, one number that decides, and no mixing."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
if np is not None:
    from research.brain import exam, fixed, hundred


@unittest.skipUnless(np, "NumPy is not installed")
class HundredTests(unittest.TestCase):
    def test_the_plan(self):
        plan = hundred.plan(200)
        self.assertEqual(len(set(plan)), 200)
        self.assertEqual([(line, start, 1 - side) for line, start, side in plan[:100]], plan[100:])
        self.assertEqual(hundred.plan(), plan[:100])
        for (number, line, side, opening), (name, start, ours) in zip(fixed.fixed("hundred", 3), plan):
            self.assertEqual((line, opening.id, side), (name, start, ours))
            again, dice = exam.place(name, start)
            self.assertEqual((again.digest(), dice), (opening.digest(), number))        # the dice come from the number
        self.assertEqual(exam.place("1v1", "D01")[1], 0)                                 # the old exam as it was

    def test_a_folder_of_shifts(self):
        def shift(where, opening, side, seconds, game):
            result = exam.rehearsal(where, opening, seconds)
            result["teams"][side]["targets"] = 1
            return result

        with TemporaryDirectory() as box, mock.patch("builtins.print"):
            a, b = Path(box) / "a", Path(box) / "b"
            for folder, n in ((a, 12), (b, 11)):
                self.assertEqual(hundred.play(folder, None, n, seconds=1, game=False, rule=(folder.name, shift)), n)
            rows = hundred.read(a)
            self.assertEqual([(r["lineup"], r["start"], r["side"]) for r in rows], hundred.plan(12))
            text = "\n".join(hundred.table(rows))
            self.assertIn("in 100 shifts: +100 (+100 to +100): BETTER", text)
            self.assertIn("IN OUR POND", text)
            self.assertEqual([hundred.group(r) for r in rows[:10]].count("more men"), 3)
            self.assertIn("from the same 11 shifts", hundred.versus(rows, hundred.read(b)))
            self.assertIn(": not known", hundred.versus(rows, hundred.read(b)))
            next(b.glob("*.json")).replace(a / next(a.glob("*.json")).name)              # a shift of another brain
            with self.assertRaises(SystemExit):
                hundred.read(a)
            self.assertEqual(hundred.table([]), ["No shift of the hundred is here"])

    def test_the_number_that_decides(self):
        self.assertIn("not known", hundred.number([1, -1] * 20))
        self.assertIn("WORSE", hundred.number([-1, 0] * 20))
        self.assertIn("too few", hundred.number([1] * 9))


if __name__ == "__main__":
    unittest.main()
