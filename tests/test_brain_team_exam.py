"""The exam of our brain with CODEX's hands: the wires in the pond, the table and the rule against the bar."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import zipfile


@unittest.skipUnless(find_spec("torch"), "needs PyTorch, see research/brain/README.md")
class TeamExam(unittest.TestCase):
    def test_two_shifts_in_the_pond_give_a_table_and_a_package(self):
        from research.brain import exam, net, team_exam
        with TemporaryDirectory(ignore_cleanup_errors=True) as box:
            box, said = Path(box), StringIO()
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), box / "new-brain.npz")
            shifts = [("4v1", "D01", 0), ("1v1", "D01", 1)]
            with redirect_stdout(said):
                self.assertEqual(team_exam.go(box / "team", box / "new-brain.npz", None, shifts, seconds=1, game=False), 0)
            text = said.getvalue()
            self.assertIn("SUMMARY READY", text)
            self.assertIn("2 of 56 shifts of the exam, IN OUR POND AND NOT IN THE GAME", text)
            self.assertIn("our brain, WITHOUT Read", text)              # nobody shall take the pond for the real thing
            self.assertNotIn("CODEX's Read hands", text)
            with zipfile.ZipFile(box / "team/team.zip") as z:
                self.assertEqual(sorted(z.namelist()), ["1v1-D01-blue.json", "1v1-D01-blue.npz", "4v1-D01-red.json", "4v1-D01-red.npz", "table.txt"])
            with redirect_stdout(said := StringIO()):                   # the same line again plays nothing
                self.assertEqual(team_exam.go(box / "team", box / "new-brain.npz", None, shifts, seconds=1, game=False), 0)
            self.assertNotIn("played in", said.getvalue())
            self.assertEqual(len(exam.marks(box / "team/shifts")), 2)

    def test_who_gave_the_orders_and_the_dice_of_the_exam(self):
        """The hands get seed 0 like every brain in its exam, and their row of orders goes into the sheet."""
        from unittest import mock
        import numpy as np
        from research.brain import net, team_exam
        from research.brain.apprentice import NIGHT, pond_leg
        from research.brain.player import Player
        from research.response import duet
        with TemporaryDirectory(ignore_cleanup_errors=True) as box:
            box, seeds = Path(box), []
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), box / "new-brain.npz")

            def hands(where, opening, side, seconds, game, seed):
                seeds.append(seed)
                line = Player(box / "new-brain.npz", seed=seed, **NIGHT)
                result = pond_leg(where, opening, seconds, *((None, line) if side else (line, None)))
                result["gave"] = np.tile(np.array([[2, 0, 0, 0]], "i1"), (result["frames"], 1))
                return result

            with mock.patch.object(duet, "rule", lambda weights, brain: ("DUET-2 HYBRID test", hands)):
                name, leg = team_exam.rule(box, box / "new-brain.npz")
            from phl_brains.ctu import openings
            self.assertEqual(name, "DUET-2 HYBRID test")
            leg(box / "shift", openings.schedule(["D01"], "1v1-g")[0], 1, 1, True)
            self.assertEqual(seeds, [0])
            with np.load(box / "shift/sheet.npz", allow_pickle=False) as z:
                self.assertTrue((z["gave"] == [2, 0, 0, 0]).all())
                facts = json.loads(str(z["facts"]))
                self.assertEqual((facts["side"], facts["start"]), (1, "D01"))
                self.assertEqual(len(z["gave"]), len(z["busy"]))

    def test_the_rule_against_the_bar(self):
        from research.brain.team_exam import verdict
        row = lambda targets, seconds: dict(mine=dict(targets=targets, controlTicks=100 * seconds), theirs=dict(targets=0, controlTicks=0))
        keys = range(25)                                                # limits: 4 shots on target, 27.5 seconds with the puck
        team = lambda targets, seconds: {k: row(targets if k == 0 else 0, seconds if k == 0 else 0) for k in keys}
        self.assertIn("AHEAD", verdict(team(4, 0), team(0, 0)))
        self.assertIn("BEHIND", verdict(team(0, 100), team(4, 0)))      # shots on target come before the puck
        self.assertIn("AHEAD", verdict(team(3, 28), team(0, 0)))
        self.assertIn("LEVEL", verdict(team(3, 27), team(0, 0)))
        self.assertIn("No word", verdict({k: row(9, 9) for k in range(23)}, team(0, 0)))


if __name__ == "__main__":
    unittest.main()
