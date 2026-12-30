"""The network of research/brain: its tokens, its masks, its memory, its learning and the player for the game."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch
    from research.brain import corpus, learn, net, see
    from research.brain.player import Player
except ImportError:
    torch = None

SMALL = dict(d=32, layers=1, heads=2, cells=24)


@unittest.skipUnless(torch, "PyTorch is not installed")
class NetTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(0)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def scenes(self, n=6, length=7, seed=3):
        """What the skaters of 2n teams see in made up rinks with all kinds of line-ups."""
        return learn.unpack(learn.Toy(seed=seed).batch(n, length))

    def test_tokens(self):
        c = torch.zeros(4000, 8)
        c[:, :2] = torch.randint(-1, 2, (4000, 2))
        c[:, 2:5] = torch.randint(0, 2, (4000, 3))
        c[:, 5] = torch.randint(-4, 5, (4000,))
        c[:, 6], c[:, 7] = torch.rand(4000) * 105 - 25, torch.rand(4000) * 185 - 92.5
        k = net.encode(c)
        self.assertTrue(((k >= 0) & (k < torch.tensor(net.SIZES))).all())
        back = net.decode(k)
        self.assertTrue(torch.equal(back[:, :6], c[:, :6]))
        self.assertLessEqual(float((back[:, 6:] - c[:, 6:]).abs().max()), net.STEP / 2 + 1e-4)
        self.assertTrue(torch.equal(net.encode(back), k))
        every = torch.arange(72)[:, None].expand(-1, 4) % torch.tensor(net.SIZES)
        self.assertTrue(torch.equal(net.encode(net.decode(every)), every))
        o, m = net.mirror(torch.ones(1, 152), c)
        self.assertTrue(torch.equal(net.decode(net.encode(m))[:, [0, 5]], -back[:, [0, 5]]))

    def test_one_list_of_names(self):
        self.assertIs(net.WHO, corpus.WHO)
        self.assertEqual(net.WHO[:4], ("nobody", "elite", "ranked", "house"))
        self.assertLessEqual(len(net.WHO), net.LUCK)
        brain, x = net.Brain(**SMALL).eval(), self.scenes(n=1)
        said = [brain.evaluate(x.obs, x.roles, brain.start(2), x.tokens, style=s)[0].sum().item() for s in (30, 30 + 3 * net.LUCK, 3 * net.LUCK, 0)]
        self.assertEqual(len(set(said)), 4)

    def test_mirror_is_the_mirror_of_the_rink(self):
        b = learn.Toy(seed=5).batch(5, 4)
        seen = b.look()
        for k, across in dict(puck=(0, 3), body=(0, 2, 4, 7, 10), body3=(0, 2, 4, 7, 10), flag=(4, 6), flag3=(4, 6)).items():
            sign = torch.ones(getattr(b, k).shape[-1])
            sign[list(across)] = -1
            setattr(b, k, getattr(b, k) * sign)
        b.hand = -b.hand
        flipped, _ = net.mirror(seen, torch.zeros(1, 8))
        self.assertLess(float((b.look() - flipped).abs().max()), 1e-3)

    def test_empty_places_change_nothing(self):
        brain, x = net.Brain(**SMALL).eval(), self.scenes()
        noisy = x.obs.clone()
        noisy[(x.roles == 0).expand(len(x.obs), -1, 4)] = 77.
        them = noisy[..., see.SELF:].reshape(*noisy.shape[:-1], 9, 12)
        gone = them[..., 2] == see.FAR
        keep = them[..., 2].clone()
        them[gone] = torch.randn_like(them[gone]) * 9
        them[..., 2] = keep
        noisy[..., see.SELF:] = them.flatten(-2)
        self.assertTrue(gone.any() and (x.roles == 0).any())
        m = brain.start(x.obs.shape[1])
        with torch.no_grad():
            a, b = (brain.evaluate(o, x.roles, m, x.tokens) for o in (x.obs, noisy))
        for p, q in zip(a, b):
            self.assertLess(float((p - q).abs().max()), 1e-5)
        self.assertEqual(float(a[0][(x.roles == 0).expand(len(x.obs), -1, 4)].abs().sum()), 0)

    def test_act_and_evaluate_agree(self):
        for way in {}, dict(hide=True), dict(hide=True, numb=True), dict(numb="always"):
            with self.subTest(way):
                self.agree(**way)

    def agree(self, **way):
        brain, x = net.Brain(**SMALL).eval(), self.scenes(length=9)
        steps, B = x.obs.shape[:2]
        fresh = torch.rand(steps, B) < .2
        x.obs[:, ::3, :, 40] = (torch.rand(steps, len(x.roles[::3]), 4) < .1).float()
        g, m = torch.Generator().manual_seed(1), brain.start(B)
        logp, value, tokens, first = [], [], [], m.clone()
        for t in range(steps):
            m[fresh[t]] = 0
            c, k, p, v, m = brain.act(x.obs[t], x.roles, m, generator=g, **way)
            self.assertTrue(torch.equal(net.encode(c)[x.roles > 0], k[x.roles > 0]))
            self.assertEqual(float(c[x.roles == 0].abs().sum()), 0)
            logp.append(p), value.append(v), tokens.append(k)
        with torch.no_grad():
            p, entropy, v, tables = brain.evaluate(x.obs, x.roles, first, torch.stack(tokens), fresh, full=True, **way)
        self.assertEqual(p.shape, (steps, B, 4, 4))
        self.assertLess(float((p - torch.stack(logp)).abs().max()), 1e-4)
        self.assertLess(float((v - torch.stack(value)).abs().max()), 1e-4)
        self.assertEqual([a.shape[-1] for a in tables], list(net.SIZES))
        self.assertTrue((entropy[:, x.roles > 0] > 1).all())

    @(torch.no_grad() if torch else lambda f: f)
    def test_alone_and_in_a_batch(self):
        brain, x = net.Brain(**SMALL).eval(), self.scenes()
        whole = brain.evaluate(x.obs, x.roles, brain.start(x.obs.shape[1]), x.tokens)
        for j in range(x.obs.shape[1]):
            one = brain.evaluate(x.obs[:, j:j + 1], x.roles[j:j + 1], brain.start(1), x.tokens[:, j:j + 1])
            for p, q in zip(whole, one):
                self.assertLess(float((p[:, j:j + 1] - q).abs().max()), 1e-4)

    def test_given_tokens_are_kept(self):
        brain, x = net.Brain(**SMALL).eval(), self.scenes()
        which = torch.zeros(x.obs.shape[1], 4, 4, dtype=torch.bool)
        which[..., 0] = True
        _, k, p, _, _ = brain.act(x.obs[0], x.roles, brain.start(len(which)), keep=(which, x.tokens[0]))
        here = x.roles > 0
        self.assertTrue(torch.equal(k[here][:, 0], x.tokens[0][here][:, 0]))
        self.assertFalse(torch.equal(k[here][:, 1:], x.tokens[0][here][:, 1:]))
        self.assertTrue((p[here] < 0).all())

    def test_one_moment_can_be_learned_by_heart(self):
        torch.manual_seed(1)
        brain, x = net.Brain(d=64, layers=1, heads=2, cells=32), self.scenes(n=2, length=6, seed=9)
        g = torch.Generator().manual_seed(2)
        x.controls = net.decode(torch.stack([torch.randint(n, x.tokens.shape[:3], generator=g) for n in net.SIZES], -1))
        x.tokens = net.encode(x.controls)
        x.last = torch.cat((x.last[:1], x.tokens[:-1] + 1))
        opt = torch.optim.Adam(brain.parameters(), 3e-3)
        for _ in range(250):
            opt.zero_grad()
            z, _ = brain(x.obs, x.roles, brain.start(x.obs.shape[1]), x.last)
            tables = brain.scores(z[x.mask], x.tokens[x.mask])
            miss = sum(-p.gather(1, x.tokens[x.mask][:, j:j + 1]).mean() for j, p in enumerate(tables))
            miss.backward()
            opt.step()
        self.assertLess(miss.item(), .1)                                    # random orders cost 15.8 before

    def test_it_learns_stops_and_goes_on(self):
        with tempfile.TemporaryDirectory() as folder:
            say = lambda *a, **k: None
            go = lambda minutes: learn.School("toy", folder, minutes, 6, "cpu", windows=8, length=8, rate=4e-3, size=SMALL, say=say)
            school = go(60)
            quiz = school.quiz
            before = learn.check(school.slow, quiz, school.amp)["hidden"]
            school.run(stop=30)
            again = go(60)
            self.assertEqual(again.now["step"], 30)
            for p, q in zip(school.brain.parameters(), again.brain.parameters()):
                self.assertTrue(torch.equal(p, q))
            again.run(stop=90)
            after = learn.check(again.slow, quiz, again.amp)["hidden"]
            for k in ("feet", "yaw", "pitch"):
                self.assertLess(after[k], .85 * before[k])
            told = again.report()
            self.assertEqual(set(told["notice"]), set(learn.CROWDS))
            self.assertTrue(learn.playable(Path(folder)))
            # half a file, and the state of another network: put aside, begin anew
            state = Path(folder) / "state.pt"
            whole = state.read_bytes()
            state.write_bytes(whole[:len(whole) // 2])
            self.assertEqual(go(60).now["step"], 0)
            self.assertTrue((Path(folder) / "state.bad.pt").exists() and not state.exists())
            state.write_bytes(whole)
            other = learn.School("toy", folder, 60, 6, "cpu", windows=8, length=8, size={**SMALL, "d": 48}, say=say)
            self.assertEqual((other.now["step"], other.brain.config["d"], state.exists()), (0, 48, False))

    @(torch.no_grad() if torch else lambda f: f)
    def test_a_line_that_does_not_feel_its_sticks(self):
        """Everybody of the red team holds his stick somewhere else. The puck is on the same blades as before."""
        b = learn.Toy(seed=11).batch(40, 6)
        free = lambda b: ((b.puck[:, :, None, :3] - b.body[..., 7:10]).norm(dim=-1) > 1).all(2).all(1) & ((b.puck[:, :, None, :3] - b.body3[..., 7:10]).norm(dim=-1) > 1).all(2).all(1)
        before, last = learn.unpack(b), None
        ok, g = free(b), torch.Generator().manual_seed(4)
        for a in (b.body, b.body3):
            a[:, :, :4, 7:13] = (a[:, :, :4, 7:13] + torch.randn(*a.shape[:2], 4, 6, generator=g)) * (b.roles[:, :, :4, None] > 0)
        after = learn.unpack(b)
        ok = (ok & free(b)).repeat_interleave(2) & (torch.arange(80) % 2 == 0)
        self.assertGreater(int(ok.sum()), 10)
        x, y = before.obs[:, ok], after.obs[:, ok]
        roles, last = before.roles[ok], before.last[:, ok]
        other = torch.cat((last[..., :1], torch.stack([torch.randint(1, n + 1, last.shape[:-1], generator=g) for n in net.SIZES[1:]], -1)), -1)
        shut = torch.zeros(x.shape[:3], dtype=torch.bool)
        shut[:, ::2] = True
        for torso in (SMALL, {**SMALL, "layers": 2}):
            brain = net.Brain(**torso).eval()
            think = lambda obs, last, numb: brain(obs, roles, brain.start(len(roles)), last, None, None, shut, numb.expand(len(obs), -1, 4))[0]
            every, none = torch.ones(len(roles), 4, dtype=torch.bool), torch.zeros(len(roles), 4, dtype=torch.bool)
            self.assertLess(float((think(x, last, every) - think(y, other, every)).abs().max()), 1e-5)
            self.assertGreater(float((think(x, last, none) - think(y, last, none)).abs().max()), 1e-2)
            self.assertGreater(float((think(x, last, none) - think(x, other, none)).abs().max()), 1e-3)
            self.assertGreater(float((think(x, last, none) - think(x, last, every)).abs().max()), 1e-2)
            # the same one by one in the game, with a memory. Nobody has the puck, so True hides as much as "always"
            for way in True, "always":
                m, n = brain.start(len(roles)), brain.start(len(roles))
                for t in range(len(x)):
                    (c, *_, m), (d, *_, n) = (brain.act(o[t], roles, k, heat=0, hide=True, fine=True, numb=way) for o, k in ((x, m), (y, n)))
                    self.assertLess(float((c - d).abs().max()), 1e-3)

    @(torch.no_grad() if torch else lambda f: f)
    def test_a_lesson_with_the_stick_at_rest(self):
        """rest: in this part of the windows without the feeling the blade seems to be at rest. What he feels stays, and so does play."""
        brain, x, real, heard = net.Brain(**SMALL).eval(), self.scenes(n=24, length=9), net.numbed, []
        x.obs[2, ::3, 0, 40] = 1.                                           # some have the puck, and feel their stick from then on

        def listen(obs, own=None, rest=None):
            heard.append((obs, own, rest, real(obs, own, rest)))
            return heard[-1][-1]

        same = learn.loss(brain, x, torch.Generator().manual_seed(1), numb=1.)[0]
        with mock.patch.object(net, "numbed", listen):
            for rest in 0., 1., .5:
                value = learn.loss(brain, x, torch.Generator().manual_seed(1), numb=1., rest=rest)[0]
                self.assertEqual(float(value) == float(same), rest == 0)
            brain.act(x.obs[0], x.roles, brain.start(len(x.roles)), heat=0, hide=True, numb=True)
        quiet, seat = torch.tensor(net.REST), (x.roles > 0).expand(9, -1, 4)
        for (obs, own, rest, out), part in zip(heard, (0., 1., .5, 0.)):
            aim = real(obs, own)
            self.assertTrue(own.any())
            self.assertTrue(torch.equal(out[~own][:, net.MINE], obs[~own][:, net.MINE]))           # what he feels is true
            still = torch.zeros_like(own) if rest is None else rest
            self.assertTrue(torch.equal(out[own & still][:, 24:27], quiet.expand(int((own & still).sum()), 3)))
            self.assertTrue(torch.equal(out[~still], aim[~still]))
            self.assertGreater(float((aim[own][:, 24:27] - quiet).abs().max()), .1)                 # the two are not the same
            self.assertEqual((bool(still.all()), bool(still.any())), {0.: (False, False), 1.: (True, True), .5: (False, True)}[part])
            if part == .5:                                                  # one die for a window
                window = torch.arange(len(x.roles))[None, :, None].expand(9, -1, 4)[seat]
                self.assertTrue(all(len(still[window == k].unique()) == 1 for k in window.unique()))
        self.assertFalse(heard[0][1].all())

    def test_what_he_still_knows_without_feeling_his_stick(self):
        x = self.scenes(n=30)
        obs = x.obs[(x.roles > 0).expand(len(x.obs), -1, 4)]
        numb = net.numbed(obs)
        same = torch.ones(152, dtype=torch.bool)
        same[[*range(24, 30), 43, *(see.SELF + see.EACH * k + j for k in range(3) for j in (6, 7, 8))]] = False
        self.assertTrue(torch.equal(numb[:, same], obs[:, same]))
        self.assertTrue(torch.equal(net.numbed(numb), numb))
        mates, seen = numb[:, see.SELF:].view(-1, 9, 12)[:, :3], obs[:, see.SELF:].view(-1, 9, 12)[:, :3]
        here = seen[..., 2] < 100
        self.assertTrue(torch.equal((mates[..., 8] < net.TOUCH)[here], (seen[..., 8] < net.TOUCH)[here]) and here.any() and (~here).any())
        self.assertTrue(torch.equal(mates[~here], seen[~here]))
        # his blade seems to be on the puck of 0.1 s later where he can reach it, in front of him when the puck is far, and always where a stick can be
        side, front = obs[:, 15] + .1 * (obs[:, 19] - obs[:, 3]), obs[:, 16] + .1 * (obs[:, 20] - obs[:, 4])
        flat = torch.hypot(side + net.OFF * obs[:, 10], front - net.AHEAD)
        close, far = (flat > .5) & (flat < 1.9) & (front > .4), flat > 3.3
        self.assertTrue(close.any() and far.any())
        self.assertLess(float((numb[:, 24:26] - torch.stack((side, front), -1))[close].abs().max()), 1e-4)
        self.assertTrue(torch.equal(numb[far][:, 24:27], torch.tensor(net.REST).expand(int(far.sum()), 3)))
        pitch, yaw = learn.pose(numb)
        self.assertTrue(bool((pitch > 35).all() and (pitch < 80.5).all() and (yaw.abs() < 92.6).all()))
        flipped = net.mirror(net.numbed(obs), torch.zeros(1, 8))[0] - net.numbed(net.mirror(obs, torch.zeros(1, 8))[0])
        self.assertLess(float(flipped.abs().max()), 1e-5)

    @(torch.no_grad() if torch else lambda f: f)
    def test_he_feels_his_stick_while_he_has_the_puck(self):
        """The one with the puck knows his blade, his mates still do not hear of it. He knows it for 12 decisions after the puck is gone."""
        x = self.scenes(n=60, length=3)
        owner = (x.obs[0, ..., 40] > 0) & (x.roles > 0)
        pick = (owner.sum(1) == 1) & ((x.roles > 0).sum(1) > 1)
        obs, roles, owner = x.obs[:1, pick], x.roles[pick], owner[pick]
        self.assertGreater(len(roles), 3)
        own = torch.zeros(60, 5, 4, dtype=torch.bool)
        own[3, 0, 1] = own[4, 0, 1] = own[30, 0, 1] = own[10, 1, 2] = own[2, 2, 0] = True
        fresh = torch.zeros(60, 5, dtype=torch.bool)
        fresh[8, 2] = True
        feels, left = net.feeling(own, torch.tensor([[0.] * 4] * 4 + [[5.] * 4]), fresh)
        want = torch.zeros_like(own)
        want[3:17, 0, 1] = want[30:43, 0, 1] = want[10:23, 1, 2] = want[2:8, 2, 0] = want[:5, 4] = True
        self.assertTrue(torch.equal(feels, want) and not left.any())
        now = torch.zeros(5, 4)
        for t in range(60):                                                 # one by one, with the memory
            one, now = net.feeling(own[t:t + 1], now if t else torch.tensor([[0.] * 4] * 4 + [[5.] * 4]), fresh[t:t + 1])
            self.assertTrue(torch.equal(one[0], want[t]))
        other, brain = obs.clone(), net.Brain(**SMALL).eval()
        other[0, ..., 24:29] += .1 * owner[..., None]
        other[0, ..., 29] += .05 * owner
        for way, least in (True, 1e-4), ("always", 0.):
            a, b = (brain.act(o[0], roles, brain.start(len(roles)), heat=0, hide=True, numb=way)[2] for o in (obs, other))
            self.assertEqual(float((a - b)[owner].abs().max()) > 1e-4, least > 0)
        told = learn.loss(brain, x, torch.Generator().manual_seed(0), numb=.75)[0]
        self.assertTrue(torch.isfinite(told))

    @(torch.no_grad() if torch else lambda f: f)
    def test_a_brain_that_copies_its_stick_is_found(self):
        x = self.scenes(n=30)
        obs = x.obs[(x.roles > 0).expand(len(x.obs), -1, 4)]
        pitch, yaw = learn.pose(obs)
        high = learn.held(obs, pitch.clamp(30, 60), yaw.clamp(-60, 60))
        again = learn.pose(high)
        self.assertLess(float((learn.held(high, *again) - high).abs().max()), 1e-3)
        self.assertTrue(torch.equal(high[:, [*range(24), 28, *range(30, 40), *range(41, 152)]], obs[:, [*range(24), 28, *range(30, 40), *range(41, 152)]]))
        self.assertLess(float((torch.hypot(high[:, 15] - high[:, 24], high[:, 16] - high[:, 25]) - (high[:, 29] ** 2 - (high[:, 18] - high[:, 26]) ** 2).clamp(min=0).sqrt()).abs().max()), 1e-3)

        class Parrot(net.Brain):
            """Its thoughts are the pose of its own blade."""
            def forward(self, obs, roles, memory, last, fresh=None, style=None, hide=None, numb=None):
                p, y = learn.pose(obs)
                return torch.stack(((y + 92.5) / net.STEP, (p + 25) / net.STEP), -1), memory

        class Pick(torch.nn.Module):
            def __init__(self, j):
                super().__init__()
                self.j = j

            def forward(self, z):
                return torch.zeros(len(z), 72) if not self.j else -(torch.arange(net.SIZES[self.j]) - z[:, self.j - 1:self.j]) ** 2 * 4.
        brain = Parrot(**SMALL).eval()
        brain.pick, brain.after = torch.nn.ModuleList(Pick(j) for j in range(3)), torch.nn.ModuleList((torch.nn.Linear(9, 2), torch.nn.Linear(8, 2)))
        for q in brain.after.parameters():
            q.zero_()
        got = learn.copies(brain, [learn.Toy(seed=2).batch(60, 16)], learn.School.amp.__get__(SimpleNamespace(cuda=False)))
        self.assertTrue(all(.9 < got[q] < 1.05 for q in ("pitch", "yaw")), got)
        calm = learn.copies(net.Brain(**SMALL).eval(), [learn.Toy(seed=2).batch(60, 16)], learn.School.amp.__get__(SimpleNamespace(cuda=False)))
        self.assertTrue(all(abs(calm[q]) < .05 for q in calm), calm)

    def test_an_older_brain_goes_on(self):
        """The first run's network had one input less. Its brain plays as before, and its state goes on learning."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            go = lambda numb=0.: learn.School("toy", folder, 60, 6, "cpu", windows=4, length=8, rate=4e-3, size=SMALL, say=lambda *a, **k: None, numb=numb)
            school = go()
            school.run(stop=3)
            older = lambda d: {k: v[:, :-1].clone() if k == "me.weight" else v for k, v in d.items()}
            s = torch.load(folder / "state.pt", weights_only=True)
            for k in ("brain", "slow"):
                s[k] = older(s[k])
            first = s["opt"]["state"][0]
            for k in ("exp_avg", "exp_avg_sq"):
                self.assertEqual(first[k].shape, school.brain.me.weight.shape)
                first[k] = first[k][:, :-1].clone()
            torch.save(s, folder / "state.pt")
            with np.load(folder / "brain.npz", allow_pickle=False) as z:
                np.savez(folder / "old.npz", **{k: z[k][:, :-1] if k == "me.weight" else z[k] for k in z.files})
            brain, x = net.load(folder / "old.npz"), self.scenes()
            self.assertEqual(float(brain.me.weight[:, -1].abs().max()), 0)
            again = go(.5)
            self.assertEqual((again.now["step"], (folder / "state.bad.pt").exists()), (3, False))
            self.assertEqual(float(again.brain.me.weight[:, -1].abs().max()), 0)
            self.assertTrue(torch.equal(again.brain.me.weight[:, :-1], school.brain.me.weight[:, :-1]))
            self.assertTrue(torch.equal(again.opt.state[again.brain.me.weight]["exp_avg"][:, :-1], school.opt.state[school.brain.me.weight]["exp_avg"][:, :-1]))
            again.run(stop=5)
            self.assertEqual((again.now["step"], again.now["skipped"]), (8, 0))
            self.assertGreater(float(again.brain.me.weight[:, -1].abs().max()), 0)
            self.assertEqual(set(learn.check(again.slow, again.quiz, again.amp)), {"known", "hidden", "numb"})
            player = Player(folder / "brain.npz", hide=True, numb=True)
            self.assertEqual(player.step(x.obs[0, 0].numpy(), x.roles[0].numpy()).shape, (4, 8))

    def test_a_full_card_is_not_the_end_and_not_for_ever(self):
        with tempfile.TemporaryDirectory() as folder:
            school = learn.School("toy", folder, 60, 6, "cpu", windows=20, length=8, size=SMALL, say=lambda *a, **k: None)
            lesson, full = school.lesson, []

            def busy(n):
                full.append(n)
                if len(full) < 6:
                    raise torch.cuda.OutOfMemoryError("full")
                return lesson(n)
            school.lesson = busy
            self.assertEqual([school.step() for _ in range(6)], [False] * 5 + [True])
            self.assertEqual(full, [20, 16, 12, 9, 7, 5])
            full.clear()
            school.lesson = lambda n: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory"))
            with self.assertRaises(MemoryError):
                for _ in range(99):
                    school.step()

    def test_a_slow_machine_measures_only_the_small_size(self):
        for cuda, took, sizes, lines in (True, 1, ["small", "middle", "big"], 3), (True, 40, ["small"], 2), (False, 40, ["small"], 1):
            clock, asked, said = [0.], [], []

            def speed(size, school):
                clock[0] += took
                asked.append(size)
                return size
            with mock.patch.object(learn, "speed", speed), mock.patch.object(learn.time, "perf_counter", lambda: clock[0]):
                learn.speeds(SimpleNamespace(cuda=cuda, say=lambda text, **k: said.append(text)))
            self.assertEqual((asked, len(said)), (sizes, lines))
            self.assertTrue(all(a.startswith("SUMMARY ") for a in said))

    def test_the_limit_on_a_graphics_card(self):
        """The Python code of torch.cuda as it is, only the driver below it is played: one of its calls wants a number and not the word cuda."""
        gb, got = 2 ** 30, []
        lowest = {"torch.cuda._lazy_init": lambda: None, "torch.cuda.memory._lazy_init": lambda: None, "torch.cuda.is_available": lambda: True,
                  "torch.cuda.current_device": lambda: 0, "torch._utils._get_current_device_index": lambda: 0,
                  "torch.cuda.get_device_properties": lambda device=None: SimpleNamespace(name="a card", total_memory=12 * gb),
                  "torch.cuda.cudart": lambda: SimpleNamespace(cudaMemGetInfo=lambda index: (11 * gb, 12 * gb)),
                  "torch.cuda.is_bf16_supported": lambda including_emulation=True: True, "torch.cuda.get_device_name": lambda device=None: "a card",
                  "torch._C._cuda_setMemoryFraction": lambda part, index: got.append((round(part, 3), index))}
        for name, call in lowest.items():
            held = mock.patch(name, call, create=True)
            held.start()
            self.addCleanup(held.stop)
        for word, index in ("cuda", 0), ("cuda:1", 1):
            self.assertEqual(learn.card(word, 8, lambda *a, **k: None), (torch.bfloat16, 8))
            self.assertEqual(got[-1], (.667, index))

    def test_the_player(self):
        x = self.scenes(n=1, length=5)
        roles, obs = x.roles[0].numpy().astype("i4"), x.obs[:, 0].numpy()
        with tempfile.TemporaryDirectory() as folder:
            file, brain = Path(folder) / "brain.npz", net.Brain(**SMALL)
            code = net.save(brain, file, step=1)
            self.assertEqual(code, net.save(brain, file, step=1))
            with np.load(file, allow_pickle=False) as z:
                self.assertTrue(all(z[k].dtype.kind in "fu" for k in z.files))
            play = lambda **kw: [(p := play.p).step(o, roles) for o in obs]
            runs = []
            for seed in (0, 0, 1):
                play.p = Player(file, seed=seed)
                play.p.reset()
                runs.append(np.stack(play()))
            self.assertTrue(np.array_equal(runs[0], runs[1]))
            self.assertFalse(np.array_equal(runs[0], runs[2]))
            from research.teamplay import checked
            for a in runs[0]:
                checked(a, roles)
            self.assertEqual(play.p.brain.notes["step"], 1)
            # he remembers the orders that he gave, also where the angle lies between two steps
            p = Player(brain, seed=3)
            given = p.step(obs[0], roles)
            told = net.encode(torch.from_numpy(given))[torch.from_numpy(roles) > 0]
            self.assertTrue(torch.equal(p.memory[0, torch.from_numpy(roles) > 0][:, -5:-1].long() - 1, told))
            # the same moment again and again: with dice that stay he keeps his mind for 5 decisions, then he may change it
            calm = Player(brain, hide=True, stay=5)
            calm.memory = still = calm.memory.clone()
            told = []
            for _ in range(20):
                calm.memory = still.clone()
                told.append(calm.step(obs[0], roles))
            self.assertTrue(all(np.array_equal(told[k], told[k - k % 5]) for k in range(20)))
            self.assertFalse(all(np.array_equal(a, told[0]) for a in told))


if __name__ == "__main__":
    unittest.main()
