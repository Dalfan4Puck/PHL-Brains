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
        fixed = lambda shooter, *o: (torch.full((len(o[0]),), chance), learned(shooter, *o)[1])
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
        """Twelve decisions of the stick, mirrored for a left hand, on feet that keep their keys. The next one begins 19 decisions later."""
        obs = self.senses()
        alone, (out, us) = self.play(self.old, obs)[0], self.play(self.new, obs, 1.)
        began, book = us.hands.began, us.brain.shooter.book.numpy()
        # not in the first decision, before he knows where his stick is, not the one on the ice, not the one without the puck
        self.assertEqual([(b["t"], b["who"]) for b in began], [(t, i) for t in (1, 20, 39) for i in (0, 1)])
        swinging = np.zeros((len(obs), 4), bool)
        for b in began:
            side, now = -1 if b["who"] == 0 else 1, slice(b["t"], b["t"] + 12)
            here = out[now, b["who"]]
            np.testing.assert_allclose(here[:, 5:8], book[b["swing"]][:len(here)] * (side, 1, side), atol=1e-5)
            np.testing.assert_array_equal(here[:, :5], np.repeat(alone[b["t"], b["who"], :5][None], len(here), 0))
            swinging[now, b["who"]] = True
        np.testing.assert_array_equal(out[~swinging], alone[~swinging])
        self.assertEqual([len(b["gap"]) for b in began], [20] * 4 + [6] * 2)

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
        obs, orders = torch.from_numpy(self.senses(30)[:, 1]), torch.tensor([[1., 1, 0, 0, 0, -2, 35, 40]]).repeat(30, 1)
        chance, score = s(obs, orders)
        self.assertTrue(((chance >= 0) & (chance <= .25)).all() and score.isfinite().all())
        torch.testing.assert_close(s.score(*net.mirror(obs, orders)), score)
        turned = obs.clone()
        turned[:, 24:29] += 1
        with mock.patch.object(shooter.Shooter, "score", lambda *_: score):
            torch.testing.assert_close(s(turned, orders)[0], chance)
        roll, pitch, yaw = s.book.unbind(-1)
        self.assertEqual(tuple(s.book.shape), (128, 12, 3))
        self.assertTrue((roll.abs() <= 5).all() and (pitch >= -25).all() and (pitch <= 80).all() and (yaw.abs() <= 92.5).all())

    def test_the_points_are_the_house_players(self):
        """The formula for the net against his own code, for 40 places with 128 strokes each, left and right hands, red and blue."""
        from phl_brains.ctu.roster.mechanics import releases
        from research.brain import see, shooter
        rng = np.random.default_rng(4)
        n, k = 40, 128
        roles = np.array([1, 0, 0, 0, 3, 1, 0, 0, 0, 3])
        body, flag, puck, hand = np.zeros((n, 10, 13), "f4"), np.zeros((n, 10, 7), "f4"), np.zeros((n, 6), "f4"), np.ones((n, 10), "f4")
        way = rng.uniform(-np.pi, np.pi, (n, 10))
        body[..., 0], body[..., 1] = rng.uniform(-11, 11, (n, 10)), rng.uniform(-25, 34, (n, 10))
        body[:, 4, :2], body[:, 9, :2] = (0, -39), (.4, 39)
        body[..., 4], body[..., 5] = np.sin(way), np.cos(way)
        puck[:, :3] = np.stack((body[:, 0, 0] + rng.uniform(-1, 1, n), np.full(n, .05), body[:, 0, 1] + rng.uniform(-1, 1, n)), 1)
        hand[:, 0] = rng.choice((-1, 1), n)
        seen = [torch.from_numpy(np.asarray(a)).float() for a in (puck, body, flag, hand)]
        obs = see.look(*seen, torch.from_numpy(np.tile(roles, (n, 1))), seen[1], seen[2], 1., 20.)[:, 0, 0]
        s = np.concatenate((rng.uniform(.2, 1, (n, k, 1)), rng.normal(size=(n, k, 3)) * .2, rng.normal(size=(n, k, 2)) * 14, rng.uniform(0, 6, (n, k, 1)), rng.uniform(.5, 4, (n, k, 3)), np.full((n, k, 1), .2)), -1)
        mine = shooter.points(torch.from_numpy(s).float(), shooter.right_handed(obs, torch.zeros(n, 8))[0]).numpy()
        his = []
        for a in range(n):
            z = np.zeros(76, "f4")
            z[4:7], z[12], z[13] = puck[a, :3], 1, hand[a, 0]
            z[12 + 7:12 + 11] = 0, np.sin(way[a, 0] / 2), 0, np.cos(way[a, 0] / 2)                    # a turn about the upright axis
            keeper = np.zeros(48, "f4")
            keeper[4], keeper[6] = body[a, 9, :2]
            sd = np.concatenate((np.zeros((k, 3)), s[a, :, 7:10], np.zeros((k, 1))), 1)
            his.append(releases.region(z, keeper, np.repeat(s[a, :, :1], 2, 1), np.ones((k, 1)), np.concatenate((s[a, :, 1:7], s[a, :, 10:]), 1)[:, None], sd[:, None])[0])
        his = np.stack(his)
        self.assertGreater(np.corrcoef(mine.ravel(), his.ravel())[0, 1], .97)
        self.assertGreater((mine.argmax(1) == his.argmax(1)).mean(), .7)

    def test_a_small_run_of_the_learning(self):
        """From the answers of the launch model to a file that plays: two networks for the strokes, then the begin. A few steps with numbers by chance."""
        from research.brain import shooter, shooter_learn
        rng = np.random.default_rng(6)

        def moments(path, number, n=240):
            obs = rng.normal(size=(n, 152)).astype("f4")
            obs[:, 9], obs[:, 10], obs[:, 29] = 0, rng.choice((-1, 1), n), .4
            ask = np.arange(0, n, 3)
            s = np.concatenate((rng.uniform(.1, 1, (len(ask), 128, 1)), rng.normal(size=(len(ask), 128, 6)), rng.uniform(.5, 3, (len(ask), 128, 3)), rng.uniform(.1, .4, (len(ask), 128, 1))), -1)
            t_ = torch.from_numpy
            torch.save(dict(obs=t_(obs), last=t_(rng.normal(size=(n, 3)).astype("f4")), feet=torch.zeros(n, 5), y=t_((np.arange(n) % 40 == 20) * 2 + (np.arange(n) % 40 == 35) * 1), t=torch.arange(n) % 80,
                            seat=torch.zeros(n, dtype=torch.long), file=t_(number + np.arange(n) // 80), asked=t_(ask), s=t_(s.astype("f4"))), path)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, redirect_stdout(StringIO()) as said:
            for number, part in ((0, "1of2"), (3, "2of2"), (90, "check")):
                moments(Path(d) / f"states-{part}.pt", number)
            for seed in (1, 2):
                shooter_learn.strokes(Path(d), seed, steps=8, wide=16, rank=4)
            shooter_learn.begin(Path(d), steps=8)
            s = shooter.load(Path(d) / "shooter.npz")
        self.assertRegex(said.getvalue(), r"strokes 2: its choice gets \d+% of the best one in held sheets, \d+% in the check games")
        self.assertRegex(said.getvalue(), r"check games, shots: \d+% of the begins that it draws lie within half a second of a true one, blind luck gives \d+%")
        self.assertEqual((s.config["wide"], s.config["rank"], s.config["nets"]), (16, 4, 2))
        chance, score = s(torch.zeros(2, 152), torch.zeros(2, 8))
        self.assertTrue(chance.isfinite().all() and score.shape == (2, 128))

    def test_the_first_form_is_refused(self):
        """Alone or in one file with a brain: it says which commit plays it, and nothing plays with half of it."""
        from research.brain import net, shooter
        first = dict(swings=128, wide=192, narrow=64)
        with np.load(self.new, allow_pickle=False) as z:
            brain = {k: z[k] for k in z.files}
        told = json.loads(brain["settings"].tobytes())
        self.assertEqual(told["shooter"]["form"], 2)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            np.savez(Path(d) / "shooter.npz", settings=np.array(json.dumps(dict(format="phl.brain.shooter.v1", config=first))))
            with self.assertRaisesRegex(ValueError, "Not a shooter of this form"):
                shooter.load(Path(d) / "shooter.npz")
            np.savez(Path(d) / "a-shoots.npz", **brain | dict(settings=np.frombuffer(json.dumps(told | dict(shooter=first)).encode(), "u1")))
            with self.assertRaisesRegex(ValueError, "The commit 848674e plays it"):
                net.load(Path(d) / "a-shoots.npz")


if __name__ == "__main__":
    unittest.main()
