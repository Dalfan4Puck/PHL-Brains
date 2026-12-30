"""The 1v0 learner gets a demonstration and its own attempt on the same ice."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "needs PyTorch")
class Solo(unittest.TestCase):
    def test_pairs_are_red_and_leave_control_shifts_alone(self):
        from research.brain import apprentice as a
        from research.brain.openings import openings
        from research.brain.solo import example

        length = len(a.CYCLE) * 2
        for r in range(4):
            self.assertEqual(a.plan(r * length + 22), ("1v0", r, "red", "teacher"))
            self.assertEqual(a.plan(r * length + 23), ("1v0", r, "red", "good"))
        self.assertTrue(example(openings("1v0", 1)[0]))
        self.assertFalse(example(openings("1v1", 1)[0]))

    def test_distinguish_student_and_teacher(self):
        from tests.test_brain_apprentice import TheApprentice
        from research.brain import apprentice as a, net
        from research.teamplay import play

        before = play.Shift
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d, TheApprentice().paper(), redirect_stdout(StringIO()) as said:
            root = Path(d) / "solo"
            for name in ("rounds", "shifts", "advice"):
                (root / name).mkdir(parents=True)
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), root / "newest.npz")
            args = ["--folder", str(root), "--part", "play", "--games", "1", "--seconds", "1", "--solo-shows"]
            for start, flag in ((22, []), (48, []), (74, ["--no-help"])):
                self.assertEqual(a.main([*args, "--turn", str(start), "--shifts", str(start + 2), *flag]), 0, said.getvalue())
            rows = a.rows(type("Args", (), dict(folder=root)))
            self.assertEqual([r["helped"] for r in rows], [True, False, False, True, False, False], said.getvalue())
            self.assertEqual(len({r["start"] for r in rows}), 3)
            self.assertEqual(play.Shift, before)
            s = a.Shelf(dict(advice=[root / "advice"]))
            counts = s.look()
            self.assertEqual((counts["advice"], counts["deeds"]), (6, 4))
            for r in rows:
                self.assertEqual((r["lineup"], r["ours"], r["link"]), ("1v0", "red", [0]))
                name = f"{r['shift']:04d}.npz"
                self.assertEqual("advice/" + Path(name).stem in s.names["deeds"], not r["helped"])
                with np.load(root / "advice" / name, allow_pickle=False) as d:
                    self.assertEqual(r["helped"], json.loads(str(d["facts"]))["helped"])
                    self.assertFalse(d["gave"][:, 1].any() or d["mask"][:, 1].any())
                    if r["helped"]:
                        np.testing.assert_array_equal(d["controls"][:, 0, 0], d["played"][:, 0, 0])
                        self.assertTrue((d["gave"][:, 0, 0] == 3).all())
                        self.assertEqual(r["moments"], 0)
                    else:
                        self.assertFalse(d["gave"].any())
            self.assertEqual(len(a.table(rows, "practice")), 2)
            self.assertEqual([r["solo_lesson"] == "Link" for r in rows], [r["helped"] for r in rows])
