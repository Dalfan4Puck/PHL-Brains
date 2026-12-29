import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "PyTorch is not installed")
class ApprenticeTest(unittest.TestCase):
    """Advice of the house player as lessons for the brain."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def sheet(self):
        from phl_brains.ctu import openings
        from research.brain import house
        facts, get = house.bundled(121)
        tape, play = get(), openings.schedule(["D01"], "5v5")[0]
        orders = tape["commands"].copy()
        tape = dict(tape, commands=orders.copy())
        tape["commands"][:, 0, 0] = 1                           # somebody else skates in slot 0, always to one side
        tape["commands"][:, 0, 6] = 40
        return tape, play, house.sheet(tape, play, orders, np.zeros(orders.shape[:2], "i1"), 0, 900)

    def test_every_line_up_meets_every_place(self):
        from research.brain import apprentice as a
        pairs = [a.plan(k) for k in range(39)]
        self.assertEqual(len(set(pairs)), 30)                   # ten line-ups, red, blue and both
        self.assertEqual({p[0] for p in pairs}, {"1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5"})

    def test_a_lesson_shows_what_the_brain_saw_and_what_he_would_do(self):
        from research.brain import apprentice as a, house, net
        from research.teamplay import observe
        tape, play, s = self.sheet()
        self.assertFalse(s["his"][0, 0])
        self.assertTrue(s["his"].sum() == 7)
        with tempfile.TemporaryDirectory() as d:
            a.write(Path(d) / "shift-0001.npz", dict(s, facts=np.array("{}")))
            book = a.Advice(d, "cpu")
            self.assertEqual(book.look(), 1)
            self.assertEqual(book.look(), 1)                    # a file is read once
            x = book.batch(1, 121, mirror=0)                    # the only window is the whole shift
        T, past = 121, np.concatenate([play.b[-4:-1], tape["b"]])
        for side in (0, 1):
            for t in (0, 1, 2, 3, 50, 120):
                seen, roles = observe(tape["b"][t], past[t], tape["f"][t, 4:10], play.roles, side, t, 900)
                np.testing.assert_allclose(x.obs[t, side].numpy(), seen, atol=2e-3)
                np.testing.assert_array_equal(x.roles[side].numpy(), roles)
        seat = tape["commands"][:T, 0, :8]
        np.testing.assert_allclose(x.controls[:, 0, 0].numpy(), s["controls"][:, 0, 0], atol=1e-6)     # his advice
        self.assertGreater(np.abs(x.controls[:, 0, 0].numpy() - seat).max(), .5)
        played = net.encode(torch.from_numpy(seat))             # his last order is what was really played
        np.testing.assert_array_equal(x.last[1:, 0, 0].numpy(), played[:-1].numpy() + 1)
        self.assertFalse(x.last[0].any())
        self.assertTrue(x.mask.all())

    def test_the_brain_learns_from_it(self):
        from research.brain import apprentice as a, learn, net
        with tempfile.TemporaryDirectory() as d:
            a.write(Path(d) / "shift-0001.npz", dict(self.sheet()[2], facts=np.array("{}")))
            book = a.Advice(d, "cpu")
            book.look()
            x = book.batch(2, 16)
        torch.manual_seed(0)
        brain = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16)
        step = torch.optim.Adam(brain.parameters(), 3e-3)
        first = None
        for _ in range(12):
            value, _ = learn.loss(brain, x)
            first = first or float(value.detach())
            step.zero_grad()
            value.backward()
            step.step()
        self.assertLess(float(value.detach()), .9 * first)


if __name__ == "__main__":
    unittest.main()
