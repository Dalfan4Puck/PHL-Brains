"""The learning code of research/brain/selfplay.py, on the toy rink: does it do what it says, and does it learn?"""

import contextlib
import copy
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    import torch
    from research.brain import selfplay, toy
except ImportError:
    torch = None


def plain_gains(reward, value, last, over, gamma, lam):
    """The slow way, one side after another, straight from the definition: a weighted sum of what every later decision adds."""
    T, B = len(reward), len(reward[0])
    out = np.zeros((T, B))
    for b in range(B):
        v = [*value[:, b], last[b]]
        for t in range(T):
            weight = 1.
            for k in range(t, T):
                out[t, b] += weight * (reward[k][b] + (0 if over[k][b] else gamma * v[k + 1]) - v[k])
                if over[k][b]:
                    break
                weight *= gamma * lam
    return out


@unittest.skipUnless(torch, "PyTorch is not installed")
class SelfplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def arena(self, seed=0, **plan):
        plan = selfplay.Plan(**dict(rinks=24, piece=16, older=0., first=0., people=0., seconds=1., goalies=.5, seed=seed) | plan)
        brain = toy.Small(24, seed)
        return plan, brain, selfplay.Arena(plan, toy.Rink(plan.rinks), toy.starts, brain)

    def test_gains_are_the_plain_sum(self):
        r = np.random.default_rng(0)
        reward, value, last, over = r.normal(size=(20, 7)), r.normal(size=(20, 7)), r.normal(size=7), r.random((20, 7)) < .15
        fast = selfplay.gains(*(torch.from_numpy(x) for x in (reward, value, last, over)), .97, .9)
        np.testing.assert_allclose(fast.numpy(), plain_gains(reward, value, last, over, .97, .9), atol=1e-12)

    def test_replay_gives_the_same_chances(self):
        """Before the first lesson the network must find its own decisions exactly as likely as when it took them."""
        for hold in (1, 3):
            plan, brain, a = self.arena(hold=hold)
            a.play(1.)
            d = a.play(1.)
            self.assertGreater(int(d.over.sum()), 5)
            logp, _, value = brain.evaluate(d.obs, d.roles, d.memory, d.tokens, d.fresh)
            ratio = ((logp - d.logp) * d.drawn).sum(-1).exp()
            self.assertLess(float((ratio - 1).detach().abs().max()), 1e-4)
            self.assertLess(float((selfplay.mean(value, d.roles > 0) - d.value).abs().max()), 1e-5)
            if hold == 3:                                               # held feet stay the same and do not count
                held = d.drawn.logical_not()[..., 0] & (d.roles > 0)
                self.assertGreater(int(held.sum()), 100)
                same = d.tokens[1:, ..., 0] == d.tokens[:-1, ..., 0]
                self.assertTrue(bool(same[held[1:]].all()))

    def test_a_new_shift_forgets_the_old_one(self):
        """fresh is true exactly one decision after over, the memory is zero there, and no return looks across."""
        plan, brain, a = self.arena(seconds=.5)
        d = a.play(0.)
        self.assertTrue(torch.equal(d.fresh[1:], d.over[:-1]))
        e = a.play(0.)
        gone = d.over[-1]
        self.assertTrue(bool((e.memory[gone] == 0).all()) and bool((e.memory[~gone & e.team[0]] != 0).any()))
        t, b = (x[0].item() for x in d.over[4:-4].nonzero(as_tuple=True))
        reward = d.reward.clone()
        reward[t + 5:, b] += 100                                        # whatever comes after the end of the shift
        gamma = .99
        one, two = (selfplay.gains(x, d.value, d.value[0] * 0, d.over, gamma, .95) for x in (d.reward, reward))
        self.assertTrue(torch.equal(one[:t + 5, b], two[:t + 5, b]))
        self.assertGreater(float((two - one)[t + 5, b]), 90)

    def test_goals_pay_the_whole_team_and_cost_the_other(self):
        plan, brain, a = self.arena(rinks=64, piece=32, seconds=3.)
        for _ in range(12):
            d = a.play(0.)
            if (d.reward != 0).any():
                break
        self.assertTrue(set(d.reward.unique().tolist()) <= {-1., 0., 1.})
        self.assertTrue(torch.equal(d.reward[:, ::2], -d.reward[:, 1::2]))
        self.assertTrue(bool(d.over[d.reward != 0].all()))

    def test_an_empty_place_changes_nothing(self):
        """Random numbers in the rows of skaters who are not there: the loss and its slopes stay the same."""
        plan, brain, a = self.arena(price=.1)
        teacher = selfplay.Teacher(plan, brain, toy.Small(24, 5))
        d = a.play(1.)
        d.men, d.all, j = d.drawn.any(-1).sum(), (d.roles > 0).sum(), torch.arange(d.value.shape[1])
        q = teacher.like_people(d)
        found = []
        for noise in (False, True):
            if noise:
                empty = d.roles == 0
                d.obs = torch.where(empty[..., None], 50 * torch.rand_like(d.obs), d.obs)
                d.logp = torch.where(empty[..., None], -9 * torch.rand_like(d.logp), d.logp)
                d.tokens = torch.where(empty[..., None], torch.zeros_like(d.tokens), d.tokens)
            brain.zero_grad()
            total, info = teacher.loss(d, j, .1, q)
            total.backward()
            found.append((float(total.detach()), torch.cat([p.grad.flatten() for p in brain.parameters() if p.grad is not None])))
        self.assertEqual(found[0][0], found[1][0])
        self.assertTrue(torch.equal(found[0][1], found[1][1]))

    def test_nobody_can_collect_the_helpers(self):
        """Players who try to earn the helpers without playing hockey: all of them get minus the potential of the start, no more."""
        def aim(r, x, z, u, hurry):
            to = torch.stack((x, z), -1)[:, None] - r.body[..., :2]
            f = r.body[..., 4:6]
            side, ahead = (to * toy.right(f)).sum(-1), (to * f).sum(-1)
            u[..., 0], u[..., 1], u[..., 6] = torch.where(side.abs() > .1 * ahead.abs(), side.sign(), 0.), hurry, 37.

        def camp(r, t, u):                                              # takes the puck to their net and waits there
            aim(r, r.puck[:, 0], r.puck[:, 2], u, 1.)
            u[..., 1] = torch.where(r.body[..., 1] > 34, -1., u[..., 1])

        def circle(r, t, u):                                            # to their net and back, again and again
            aim(r, r.puck[:, 0] * 0 + 12 * np.sin(t / 20), r.puck[:, 2] * 0 + 30 * (1 if t // 40 % 2 else .2), u, 1.)

        def touch(r, t, u):                                             # takes the puck and leaves it, again and again
            aim(r, r.puck[:, 0], r.puck[:, 2], u, 1. if t // 15 % 2 else -1.)

        def swing(r, t, u):
            aim(r, r.puck[:, 0], r.puck[:, 2], u, 1.)
            u[..., 7] = 60. * (1 if t // 6 % 2 else -1)

        n, gamma, best = 32, .5 ** (1 / 300), {}
        for player in (camp, circle, touch, swing):
            rng = torch.Generator().manual_seed(3)
            r = toy.Rink(n)
            r.reset(torch.arange(n), toy.starts(torch.tensor([[1, 0]]).expand(n, 2), torch.zeros(n, dtype=torch.bool), rng))
            phi = first = selfplay.helpers(r.puck, r.body, r.roles)
            got, raw, live = torch.zeros(n, 2), torch.zeros(n, 2), torch.ones(n, dtype=torch.bool)
            for t in range(240):
                u = torch.zeros(n, 10, 8)
                player(r, t, u)
                r.step(u[:, list(selfplay.SKATERS)].view(n, 2, 4, 8))
                over = (r.goal != 0) | (t == 239)
                now = selfplay.helpers(r.puck, r.body, r.roles) * ~over[:, None]
                got += (gamma ** t * (gamma * now - phi)) * live[:, None]
                raw += (now - phi).clamp(min=0) * live[:, None]         # what a careless helper would have paid
                phi, live = now, live & ~over
            best[player.__name__] = float(raw.sum(-1).max())
            torch.testing.assert_close(got, -first, atol=1e-4, rtol=0)
        self.assertGreater(max(best.values()), 1.5)                     # they did move a lot: a careless helper would pay more than a goal

    def test_stop_and_go_on(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            plan = selfplay.Plan(rinks=16, piece=8, older=.4, slots=2, first=.1, snapshot=2, swap=1, seconds=1., hold=2, helpers_end=.05)
            make = lambda: selfplay.Training(folder, plan, toy.Small(16), toy.Rink, toy.starts)
            one = make()
            for _ in range(3):
                one.turn(minutes=.01)
            one.report()
            one.save()
            info = [one.turn(minutes=.01) for _ in range(3)][-1]
            two = make()
            two.load()
            again = [two.turn(minutes=.01) for _ in range(3)][-1]
            for k in ("feet", "yaw", "miss", "change", "unlike", "push", "rate", "men"):
                self.assertEqual(info[k], again[k], k)
            for (k, x), y in zip(one.brain.state_dict().items(), two.brain.state_dict().values(), strict=True):
                self.assertTrue(torch.equal(x, y), k)
            self.assertTrue(torch.equal(one.arena.rink.puck, two.arena.rink.puck))
            self.assertEqual(one.ice, two.ice)
            self.assertFalse(list(Path(folder).glob("*.part")))

    def test_stops_when_it_explodes(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = selfplay.Plan(rinks=8, piece=4, older=0., first=0., seconds=1., price=0.)
            t = selfplay.Training(folder, plan, toy.Small(16), toy.Rink, toy.starts)
            t.turn()
            with torch.no_grad():
                t.brain.mix.weight[0, 0] = float("nan")
            with self.assertRaisesRegex(selfplay.Explosion, "not a number"):
                t.turn()

    def test_the_loose_puck_pays_only_after_a_hit(self):
        """What the question pays, case by case. Red's first skater holds his blade at the puck for a second."""
        def ask(hit=True, puck=(0., .08, 0.), rival=5., mate_hits=False, slip=0., until=30, blue=False):
            q, body, told = selfplay.Loose(1, "cpu"), torch.zeros(1, 10, 13), []
            me, him = (5, 0) if blue else (0, 5)
            body[..., 5] = 1
            body[0, :, 7:10] = torch.tensor(puck) + torch.tensor((9., 0., 0.))
            body[0, me, 7:10] = torch.tensor(puck) + torch.tensor((.2, 0., 0.))
            body[0, him, 7:10] = torch.tensor(puck) + torch.tensor((rival, 0., 0.))
            body[0, me, 3] = slip
            for t in range(until):
                touch = torch.zeros(1, 10)
                touch[0, me] = .1 * (hit and t == 3)
                touch[0, him] = .1 * (mate_hits and t == 5)
                told.append(int(q(SimpleNamespace(puck=torch.tensor([[*puck, 0., 0., 0.]]), body=body, flag=torch.zeros(1, 10, 7), roles=torch.ones(1, 10).long(), touch=touch))))
            return next(((t, a) for t, a in enumerate(told) if a), None)
        self.assertEqual(ask(), (13, 1))                                # hit in decision 3, then eleven decisions of control
        self.assertEqual(ask(blue=True), (13, -1))
        self.assertIsNone(ask(hit=False))                               # near the puck for a second without a hit
        self.assertIsNone(ask(rival=.25))                               # the rival's blade is as near
        self.assertIsNone(ask(slip=9.))                                 # he flies past
        self.assertIsNone(ask(puck=(0., .08, selfplay.NET + .5)))             # in the net
        self.assertIsNone(ask(puck=(0., 1.3, selfplay.NET + .5)))             # on its roof
        self.assertIsNone(ask(puck=(0., .8, 0.)))                       # in the air
        self.assertIsNone(ask(until=13))                                # not long enough

    def test_a_flying_puck_is_no_question(self):
        """The first pool had pucks 11 m high and pucks at 30 m/s in it. Nobody can take those, so they teach and measure nothing."""
        start = dict(puck=np.zeros((4, 6)), body=np.zeros((4, 10, 13)), roles=np.ones((4, 10), int))
        start["body"][:, :, 0] = 20.
        start["body"][:, 0, 0] = 4.
        start["puck"][1, 1], start["puck"][2, 3], start["body"][3, 0, 0] = 2., 20., 12.
        self.assertEqual(selfplay.Loose.fits(start).tolist(), [True, False, False, False])

    def test_cool_plays_like_the_old_one_at_that_heat(self):
        """The network with cooler scores at heat 1 draws the same orders as the old one at those heats."""
        from research.brain import net
        torch.manual_seed(5)
        old = net.Brain(**net.SHAPES["small"]).eval()
        for part in old.pick:
            torch.nn.init.normal_(part[-1].weight, std=.3)
        new = selfplay.cool(copy.deepcopy(old), selfplay.CALM)
        obs, roles, draw = torch.randn(6, 4, 152), torch.ones(6, 4).long(), lambda: torch.Generator().manual_seed(2)
        a = old.act(obs, roles, old.start(6), None, selfplay.CALM, draw(), hide=True)
        b = new.act(obs, roles, new.start(6), None, 1., draw(), hide=True)
        self.assertTrue(torch.equal(a[1], b[1]))
        again = selfplay.cool(new, [1 / h for h in selfplay.CALM])
        with torch.no_grad():
            self.assertLess(max(float((x - y).abs().max()) for x, y in zip(old.parameters(), again.parameters())), 1e-6)

    def test_it_learns_to_score_alone(self):
        """1v0, the puck on a stick in front of the net. Some seconds of learning must bring many more goals."""
        plan, brain, a = self.arena(rinks=64, piece=16, seconds=3., goalies=0., rate=2e-3, top_rate=3e-3, hold=4, price=0., batches=2)
        a.starts = lambda *k: toy.starts(*k, near=6., carry=.8)
        a.weight[:] = 0
        a.weight[:, 1, 0] = 1
        a.refill(torch.arange(plan.rinks))
        a.phi = a.potential()
        teacher, goals = selfplay.Teacher(plan, brain), []
        for k in range(48):
            teacher.lesson(a.play(1.))
            if k % 12 == 11:
                t = a.tally[0].sum((0, 1))
                goals.append(float(t[:, 2].sum() / t[0, 0]))            # goals in a shift of three seconds
                a.tally.zero_()
        self.assertGreater(goals[-1], 3 * goals[0] + .05, goals)


if __name__ == "__main__":
    unittest.main()
