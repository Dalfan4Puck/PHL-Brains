"""The shooter: a chance and a die of its own for the begin of a shot, then one whole swing, and the brain beside it stays what it is."""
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
        self.assertGreater(np.corrcoef(mine.ravel(), his.ravel())[0, 1], .99)
        self.assertGreater((mine.argmax(1) == his.argmax(1)).mean(), .9)

    def test_a_small_run_of_the_learning(self):
        """From the answers of the launch model to a file that plays: the network for the strokes, then the begin. A few steps with numbers by chance."""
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
            shooter_learn.strokes(Path(d), steps=8, wide=16, batch=16, some=20)
            shooter_learn.begin(Path(d), steps=8)
            s = shooter.load(Path(d) / "shooter.npz")
        self.assertRegex(said.getvalue(), r"strokes: its choice gets \d+% of the best swing in held sheets, \d+% in the check games")
        self.assertRegex(said.getvalue(), r"check games, shots: \d+% of the begins that it draws lie within half a second of a true one, blind luck gives \d+%")
        self.assertEqual(s.config["wide"], 16)
        chance, score = s(torch.zeros(2, 152), torch.zeros(2, 8))
        self.assertTrue(chance.isfinite().all() and score.shape == (2, 128))

    def test_the_launch_model_gets_what_it_wants_to_see(self):
        """From the senses, the last order and the turning: the numbers of placement.state for 60 skaters by chance, left and right hands, red and blue."""
        from phl_brains.ctu import assets
        from phl_brains.ctu.protocol import angles
        from phl_brains.ctu.roster.mechanics import aim, placement
        from research.brain import house, see, shooter, shooter_learn
        rng = np.random.default_rng(8)
        n = 60
        roles, hand = np.array([1, 1, 1, 1, 3, 1, 1, 1, 1, 3]), rng.choice((-1., 1.), 10)
        way, body, flag, puck = rng.uniform(-np.pi, np.pi, (1, 10)) + np.arange(n)[:, None] * rng.uniform(-.2, .2, (1, 10)), np.zeros((n, 10, 13)), np.zeros((n, 10, 7)), np.zeros((n, 6))
        body[..., :2], body[..., 2:4] = rng.uniform(-10, 10, (n, 10, 2)), rng.normal(size=(n, 10, 2)) * 4
        body[..., 4], body[..., 5], body[..., 6] = np.sin(way), np.cos(way), rng.normal(size=(n, 10)) * .1
        body[..., 7], body[..., 9] = body[..., 0] + body[..., 4] * 1.2, body[..., 1] + body[..., 5] * 1.2
        body[..., 8], body[..., 10:] = .05, rng.normal(size=(n, 10, 3)) * 3
        flag[..., :3], flag[..., 4:6], flag[..., 6] = rng.integers(0, 2, (n, 10, 3)), rng.integers(-1, 2, (n, 10, 2)), rng.integers(-3, 4, (n, 10))
        puck[:, [0, 2]], puck[:, 1], puck[:, 3:] = body[:, 0, [7, 9]] + .2, .04, rng.normal(size=(n, 3))
        b, t_ = house.rows(puck, body, flag, hand, roles)[0], lambda a: torch.from_numpy(np.asarray(a)).float()
        obs = see.look(t_(puck), t_(body), t_(flag), t_(np.tile(hand, (n, 1))), torch.from_numpy(np.tile(roles, (n, 1))), t_(body), t_(flag), 1., 20.)
        known = [k for k in range(42) if k not in (*shooter.Imagined.BLIND, 35, 36, 38)]
        for slot, me in ((0, obs[1:, 0, 0]), (6, obs[1:, 1, 1])):
            ice = np.zeros((n, 12), "f4")
            ice[:, 4:10] = puck
            z = np.stack([aim.visible(ice[k], b[k, slot], angles(b[k])[slot]) for k in range(1, n)])
            his = placement.state(z)[0]
            turn = (np.diff(way[:, slot]) + np.pi) % (2 * np.pi) - np.pi
            before = t_(np.column_stack((flag[1:, slot, 4], flag[1:, slot, 5], turn * 30))) * t_((hand[slot], 1, hand[slot]))
            orders = t_(np.column_stack((np.zeros((n - 1, 5)), flag[1:, slot, 6], np.zeros((n - 1, 2)))))
            mine = shooter.Imagined.known(*shooter.right_handed(me, orders), before).numpy()
            np.testing.assert_allclose(mine[:, known], his[:, known], atol=2e-3)
            if assets.CACHE.joinpath(assets.NAME).exists():                # and the teacher of the strokes gives the same answers, for a left hand too
                phase, book = np.arange(n - 1) % 3, shooter.load().book[:3]
                told = shooter_learn.told(SimpleNamespace(models=[shooter.launch_model()]), z.astype("f4"), np.zeros((n - 1, 8), "f4"), phase, book.numpy())
                last = torch.from_numpy(z[:, [47, 60, 61]].astype("f4")) * torch.tensor((hand[slot], 1, hand[slot])).float()
                stick = shooter.fine(book[None].expand(n - 1, -1, -1, -1), last, torch.from_numpy(phase))
                np.testing.assert_allclose(told, shooter.Imagined.ask(stick, t_(his), torch.zeros(n - 1, 8)).numpy(), atol=2e-2)

    def test_the_swing_as_the_game_makes_it(self):
        """A hundred times a second: the aim in a straight line from the order before, 3, 4 or 3 steps for a decision, and the roll one step at a time (phl_brains/ctu/host/Lineup.cs)."""
        from phl_brains.ctu.protocol import timing
        from research.brain import shooter
        book, rng = shooter.load().book.numpy(), np.random.default_rng(3)
        some, last, phase = book[rng.integers(0, 128, (9, 2))], np.column_stack((rng.integers(-4, 5, 9), rng.uniform(0, 60, 9), rng.uniform(-60, 60, 9))).astype("f4"), np.arange(9) % 3
        got = shooter.fine(*map(torch.from_numpy, (some, last, phase))).numpy()
        self.assertEqual(got.shape, (9, 2, 42, 3))
        for n in range(9):
            for m in range(2):
                roll, aim, line = last[n, 0], last[n, 1:], []
                for k in range(12):
                    start, steps = aim, timing(phase[n] + k)
                    for j in range(steps):
                        roll, aim = roll + np.sign(some[n, m, k, 0] - roll), start + (some[n, m, k, 1:] - start) * (j + 1) / steps
                        line.append((roll, *aim))
                np.testing.assert_allclose(got[n, m, :40], line, atol=1e-4)
                np.testing.assert_array_equal(got[n, m, 40:], got[n, m, [39, 39]])

    def test_he_imagines_before_he_begins(self):
        """With the switch the launch model chooses among the best swings of the network, and he begins as soon as one is good. Without it nothing of that is in the file. Here
        another one answers for the launch model."""
        from research.brain import net, shooter
        from research.brain.player import Player
        path, asked = Path(self.box.name) / "a-imagines.npz", []
        shooter.join(self.old, path, imagine=True)
        brain, plain = net.load(path), net.load(self.new)
        self.assertEqual((brain.shooter.asked, plain.shooter.asked, "imagine" in plain.shooter.config), (12, 0, False))
        self.assertFalse(any("picture" in k for k in plain.shooter.state_dict()))
        obs = self.senses()
        for k, v in ((0, 0), (11, 0), (12, 28), (13, 0), (14, 1), (15, 0), (16, .8), (32, 12), (130, 200), (3, 0), (4, 0), (19, 0), (20, 0)):
            obs[..., k] = v                                                # twelve metres in front of an empty net

        def picture(goes=.9, pace=32.):
            def answer(stick, seen, orders):
                """With the third swing that he is asked about the puck flies straight ahead, with all others back."""
                asked.append(stick)
                s = torch.zeros(*stick.shape[:2], 11)
                s[..., 0], s[..., 5], s[..., 7:10], s[..., 10] = goes, -8, .5, .2
                s[:, 2, 5] = pace
                return s
            return mock.patch.object(shooter.Imagined, "ask", staticmethod(answer))

        us = Player(path, hide=True, numb=True, heat=(.3, 0., 0., .5))
        with picture():
            out = np.stack([us.step(o, (1, 1, 1, 1)) for o in obs])
        self.assertEqual([(b["t"], b["who"]) for b in us.hands.began], [(t, i) for t in (1, 20, 39) for i in (0, 1)])
        first, book = us.hands.began[1], us.brain.shooter.book
        self.assertEqual(tuple(asked[0].shape), (2, 12, 42, 3))
        torch.testing.assert_close(asked[0][1, 2, 39], book[first["swing"], 11])     # the third one of the twelve is the one that he plays, here a right hand
        np.testing.assert_allclose(out[1:13, 1, 5:8], book[first["swing"]], atol=1e-5)
        for bad in (dict(goes=.5), dict(pace=-8.)):                         # the puck hardly goes, or no swing is good: he does not begin, and he does not wait either
            us.reset()
            with picture(**bad):
                [us.step(o, (1, 1, 1, 1)) for o in obs]
            self.assertEqual((us.hands.began, us.hands.wait.tolist()), ([], [0] * 4))
        for k, v in ((32, 50.), (20, 11.)):                                # from fifty metres, or while the puck flies past him
            away = obs.copy()
            away[..., k] = v
            us.reset()
            with picture():
                [us.step(o, (1, 1, 1, 1)) for o in away]
            self.assertEqual(us.hands.began, [])

    def test_the_launch_model_alone(self):
        """Out of the house player's public file, the same numbers as inside his team."""
        from phl_brains.ctu import assets
        from research.brain import shooter
        if not assets.CACHE.joinpath(assets.NAME).exists():
            self.skipTest("needs the weights of the house player")
        s, luck = shooter.load(imagine=True), torch.random.get_rng_state()
        obs = torch.from_numpy(self.senses(30)[:, 1])
        chance, score = s(obs, torch.zeros(30, 8), torch.zeros(30, 3))
        self.assertTrue(score.isfinite().all() and ((score > 0).sum(1) <= 12).all() and set(chance.tolist()) <= {0., 1.})
        self.assertTrue(torch.equal(luck, torch.random.get_rng_state()))   # to load it changes nobody's dice

    def test_offers_for_another_player(self):
        """None, or twelve whole orders on the feet of the last one, mirrored for a left hand. He needs the decision before, and a new shift forgets."""
        from research.brain import shooter
        offers, obs = shooter.Offers(), self.senses()
        obs[..., 0] = np.arange(len(obs))[:, None] / 30
        last = np.array([1, -1, 1, 0, 0, 2, 30, 40], "f4")
        book, every = offers.shooter.book.numpy(), lambda self, o, *_: (torch.ones(len(o)), torch.eye(128)[[7]])
        with mock.patch.object(shooter.Shooter, "forward", every):
            self.assertIsNone(offers(obs[0], 0, last))
            self.assertIsNone(offers(obs[0], 1, last))
            for seat, side in ((0, -1), (1, 1)):
                plan = offers(obs[1], seat, last)
                self.assertEqual(plan.shape, (12, 8))
                np.testing.assert_array_equal(plan[:, :5], np.repeat(last[None, :5], 12, 0))
                np.testing.assert_allclose(plan[:, 5:], book[7] * (side, 1, side))
                np.testing.assert_array_equal(plan[:, :6], plan[:, :6].round())
            self.assertEqual([(b["t"], b["who"], b["swing"]) for b in offers.began], [(1, 0, 7), (1, 1, 7)])
            self.assertIsNone(offers(obs[5], 0, last))                     # he was not asked in the decision before
            for k in (6, 7):                                               # on the ice, and without the puck
                self.assertEqual([offers(obs[k], 2, last), offers(obs[k], 3, last)], [None, None])
            self.assertEqual([offers(obs[k], 0, last) is None for k in (8, 9)], [True, False])
            offers.reset()
            self.assertIsNone(offers(obs[10], 0, last))
            self.assertEqual(len(offers.began), 3)                         # a gap forgets where he looked, a new shift also what he did
            self.assertEqual((offers(obs[2], 0, last), offers.began), (None, []))

    def test_the_brains_of_loop_4_play_as_they_did(self):
        """They carry form 2. The numbers are those of the commit f2db82b."""
        from research.brain import shooter
        s = shooter.Shooter(form=2, swings=8, wide=16, rank=4, narrow=8)
        for k, (name, v) in enumerate(sorted(s.state_dict().items())):
            v.copy_((torch.arange(v.numel()) * .37 + k).sin().view_as(v) * .3 if "unit" not in name else torch.ones_like(v))
        obs = torch.from_numpy(np.random.default_rng(5).normal(size=(4, 152)).astype("f4")) * 3
        obs[:, 9], obs[:, 10], obs[:, 130], obs[:, 142] = 0, torch.tensor([1., -1, 1, -1]), 5, 5
        chance, score = s(obs, torch.tensor([[1., 1, 0, 0, 0, -2, 35, 40]]).repeat(4, 1))
        np.testing.assert_allclose(chance, [.00577, .011624, .000943, .016913], atol=2e-6)
        np.testing.assert_allclose(score.sum(1), [.14378, .13945, .17055, .0527], atol=2e-5)

    def test_the_first_form_is_refused(self):
        """Alone or in one file with a brain: it says which commit plays it, and nothing plays with half of it."""
        from research.brain import net, shooter
        first = dict(swings=128, wide=192, narrow=64)
        with np.load(self.new, allow_pickle=False) as z:
            brain = {k: z[k] for k in z.files}
        told = json.loads(brain["settings"].tobytes())
        self.assertEqual(told["shooter"]["form"], 3)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            np.savez(Path(d) / "shooter.npz", settings=np.array(json.dumps(dict(format="phl.brain.shooter.v1", config=first))))
            with self.assertRaisesRegex(ValueError, "Not a shooter of this form"):
                shooter.load(Path(d) / "shooter.npz")
            np.savez(Path(d) / "a-shoots.npz", **brain | dict(settings=np.frombuffer(json.dumps(told | dict(shooter=first)).encode(), "u1")))
            with self.assertRaisesRegex(ValueError, "The commit 848674e plays it"):
                net.load(Path(d) / "a-shoots.npz")


if __name__ == "__main__":
    unittest.main()
