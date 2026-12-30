"""The shooter: a chance and a die of its own for the begin of a shot, then one whole swing, and the brain beside it stays what it is."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "needs PyTorch")
class TheShooter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from research.brain import net, shooter
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.box = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.old, cls.new = Path(cls.box.name) / "a-brain.npz", Path(cls.box.name) / "a-shoots.npz"
        torch.manual_seed(3)
        net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), cls.old, night="a")
        cls.code = shooter.join(cls.old, cls.new)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
        cls.box.cleanup()

    def senses(self, n=45):
        """n decisions of four skaters with the puck at the blade: a left hand, a right hand, one on the ice, and one without the puck."""
        obs = np.random.default_rng(5).normal(size=(n, 4, 152)).astype("f4")
        obs[..., 9], obs[..., 10], obs[..., 29], obs[..., 40] = 0, 1, .4, 1
        obs[:, 0, 10], obs[:, 2, 9], obs[:, 3, 29] = -1, 1, 1.6
        return obs

    def play(self, path, obs, chance=None, roles=(1, 1, 1, 1)):
        """The orders of every decision, and what it began. chance: this one instead of the learned one."""
        from research.brain.player import Player
        from research.brain.shooter import Shooter
        learned = Shooter.forward
        fixed = lambda shooter, o: (torch.full((len(o),), chance), learned(shooter, o)[1])
        with mock.patch.object(Shooter, "forward", learned if chance is None else fixed):
            us = Player(path, hide=True, numb=True, heat=(.3, 0., 0., .5))
            return np.stack([us.step(o, roles) for o in obs]), us

    def test_the_brain_stays_the_same(self):
        """Not a number is changed, an old file knows nothing of a shooter, and as long as nothing begins every order is the same to the bit."""
        from research.brain import net
        with np.load(self.old, allow_pickle=False) as a, np.load(self.new, allow_pickle=False) as b:
            for k in a.files:
                if k != "settings":
                    np.testing.assert_array_equal(a[k], b[k])
            self.assertNotIn("shooter", json.loads(a["settings"].tobytes()))
            self.assertEqual(json.loads(b["settings"].tobytes())["notes"], dict(night="a", shooter="shooter.npz"))
            self.assertTrue(all(k.startswith("shooter.") for k in set(b.files) - set(a.files)))
        self.assertIsNone(net.load(self.old).shooter)
        obs = self.senses()
        alone, never = self.play(self.old, obs), self.play(self.new, obs, 0.)
        np.testing.assert_array_equal(alone[0], never[0])
        self.assertIsNone(alone[1].hands)
        self.assertEqual(never[1].hands.began, [])

    def test_one_whole_swing(self):
        """Twelve decisions of the stick, mirrored for a left hand. The feet stay the brain's, and the next one begins 19 decisions later."""
        obs = self.senses()
        alone, (out, us) = self.play(self.old, obs)[0], self.play(self.new, obs, 1.)
        began, book = us.hands.began, us.brain.shooter.book.numpy()
        self.assertEqual([(b["t"], b["who"]) for b in began], [(t, i) for t in (0, 19, 38) for i in (0, 1)])     # not the one on the ice, not the one without the puck
        np.testing.assert_array_equal(out[..., :5], alone[..., :5])
        swinging = np.zeros((len(obs), 4), bool)
        for b in began:
            side = -1 if b["who"] == 0 else 1
            here = out[b["t"]:b["t"] + 12, b["who"], 5:8]
            np.testing.assert_allclose(here, book[b["swing"]][:len(here)] * (side, 1, side), atol=1e-5)
            swinging[b["t"]:b["t"] + 12, b["who"]] = True
        np.testing.assert_array_equal(out[~swinging], alone[~swinging])
        self.assertEqual([len(b["gap"]) for b in began], [20] * 4 + [7] * 2)

    def test_a_new_shift_forgets(self):
        """A swing ends with its shift, and the same start throws the same coin."""
        obs = self.senses(6)
        first, us = self.play(self.new, obs, .2)
        us.reset()
        self.assertEqual((us.hands.began, us.hands.beat.tolist(), us.hands.n), ([], [0] * 4, 0))
        again, more = self.play(self.new, obs, .2)
        np.testing.assert_array_equal(first, again)
        nobody = self.play(self.new, obs, 1., roles=(0, 0, 1, 1))[1]
        self.assertEqual(nobody.hands.began, [])

    def test_what_it_has_learned(self):
        """Its own stick is hidden from the begin, both hands see the same shot, and every order of the book is one that a stick can follow."""
        from research.brain import net, shooter
        s = shooter.load()
        obs = torch.from_numpy(self.senses(30)[:, 1])
        chance, score = s(obs)
        self.assertTrue(((chance >= 0) & (chance <= .25)).all() and score.isfinite().all())
        other = net.mirror(obs, torch.zeros(len(obs), 8))[0]
        torch.testing.assert_close(s.score(other), score)
        turned = obs.clone()
        turned[:, 24:29] += 1
        with mock.patch.object(shooter.Shooter, "score", lambda *_: score):
            torch.testing.assert_close(s(turned)[0], chance)
        roll, pitch, yaw = s.book.unbind(-1)
        self.assertEqual(tuple(s.book.shape), (128, 12, 3))
        self.assertTrue((roll.abs() <= 5).all() and (pitch >= -25).all() and (pitch <= 80).all() and (yaw.abs() <= 92.5).all())

    def test_the_run_in_a_rink_of_paper(self):
        """The command for the real game with everything but the physics: a file with both, marks, swings and what became of them."""
        from zipfile import ZipFile
        from research.brain import exam, shoots, shooter
        from tests import test_brain_apprentice as other
        learned = shooter.Shooter.forward
        eager = lambda s, o: (torch.ones(len(o)), learned(s, o)[1])
        shifts = [("2v2", "D03", 0), ("4v1", "D01", 1)]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, other.TheApprentice.paper(self), redirect_stdout(StringIO()) as said, \
                mock.patch.object(shoots, "plan", lambda: shifts), mock.patch.object(shooter.Shooter, "forward", eager), mock.patch.object(shooter, "REACH", 99):
            (Path(d) / "a-brain.npz").write_bytes(self.old.read_bytes())
            out, line = Path(d) / "shoots-1", [str(Path(d) / "shoots-1"), "--night", d, "--seconds", "1"]
            self.assertEqual(shoots.main(line), 0, said.getvalue())
            self.assertEqual((out / "a-shoots.npz").read_bytes(), self.new.read_bytes())
            rows = exam.marks(out / "shifts")
            self.assertEqual([(r["lineup"], r["side"], r["frames"], r["way"]["name"], r["way"]["numb"], r["brain"]) for r in rows],
                             [("4v1", 1, 30, "shoots", True, f"shoots {self.code}"), ("2v2", 0, 30, "shoots", True, f"shoots {self.code}")])
            began = shoots.swings(out, rows)
            self.assertEqual([(b["shift"], b["t"], b["who"]) for b in began], [("4v1-D01", 0, 0), ("4v1-D01", 19, 0), ("2v2-D03", 0, 0), ("2v2-D03", 0, 1), ("2v2-D03", 19, 0), ("2v2-D03", 19, 1)])
            self.assertTrue(all(b["end"] in shoots.ENDS for b in began))
            before = sorted(p.name for p in out.rglob("*"))
            self.assertEqual(shoots.main(line), 0)                  # the same line once more plays nothing again
            self.assertEqual(sorted(p.name for p in out.rglob("*")), before)
            with ZipFile(out / "shoots-1.zip") as z:
                self.assertEqual(sorted(z.namelist()), sorted(["table.txt", *(f"shifts/{name}{end}" for name in ("2v2-D03-red", "4v1-D01-blue") for end in (".json", "-1.npz"))]))
                self.assertIn("It began 6 shots in 0 minutes", z.read("table.txt").decode())

    def test_what_a_swing_became(self):
        """The scorer's word counts first, then who has the puck next."""
        from types import SimpleNamespace as Some
        from research.brain import exam, shoots
        event = lambda actor, at, **more: dict(event="shot", actor=actor, tick=round(at / .3), **{"onTarget": False, "result": "wide", **more})
        cases = ((event(6, 9), 6, "wide or blocked"), (event(6, 9, onTarget=True, result="keeper"), 6, "on target"), (event(6, 9, onTarget=True, result="goal"), 6, "goal"), (event(6, 40), 6, "he still had it"),
                 (event(5, 9), 5, "a pass by accident"), (event(0, 9), 0, "lost"), (event(0, 9), None, "loose"))
        for e, owner, end in cases:
            runs = [(0, 5, 6)] + ([(30, 50, owner)] if owner is not None else [])
            with mock.patch.object(exam, "from_tape", lambda *_: Some(puck=0, body=0, flag=0, roles=0)), mock.patch.object(exam, "spells", lambda *_: (runs, None)):
                self.assertEqual(shoots.became([dict(t=0, who=1)], {}, dict(events=[e]), 1)[0]["end"], end)


if __name__ == "__main__":
    unittest.main()
