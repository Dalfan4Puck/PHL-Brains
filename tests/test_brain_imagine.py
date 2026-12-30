"""The man who tries out many ways to play the next second in the fast rink."""
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


def ice():
    """Is there a fast rink here? It needs a C++ compiler."""
    if torch is None:
        return False
    from research.brain.rink import Rink
    try:
        Rink(1)
    except RuntimeError:
        return False
    return True


def by_hand(man, seat, all_, plans, ask, seed):
    """The tries once more, decision by decision in PyTorch. So he was judged in the slow rink, before imagine.cpp was there."""
    from research.brain.imagine import SKATERS, Loose, stick
    from research.brain.rink import TIMING
    r, K = man.rink, man.tries
    q, side = Loose(K), seat // 5
    q.run, q.miss, q.hit = (v.long().expand(K, -1) for v in ask.view(3, 8))
    orders = all_.expand(K, -1, -1).clone()
    orders[:, seat, 5], orders[:, seat, 12] = plans[:, 18], 1
    worth, got, best = torch.zeros(K), torch.zeros(K, dtype=torch.bool), torch.full((K,), 9.)
    for h in range(man.ahead):
        part = h * 3 // man.ahead
        orders[:, seat, :5] = plans[:, 5 * part:5 * part + 5]
        orders[:, seat, 6:8] = stick(r, seat, plans[:, 15:17], plans[:, 17])
        r.engine.step(r.row, orders, TIMING[(man.main.t + h) % 3], man.main.t + h, seed, r.noise, r.bump)
        said = q(r) * (1 - 2 * side)
        worth += torch.where(got, 0., said * (2. - h / man.ahead))
        got |= said != 0
        him, x, v = r.s["now"][:, seat], r.s["x"], r.s["v"]
        miss = (him[:, 7:10] - x).norm(dim=-1) + .04 * torch.hypot(him[:, 2] - v[:, 0], him[:, 3] - v[:, 2])
        best = torch.minimum(best, miss)
    run = q.run[:, SKATERS.index(seat)].float() / q.HELD
    return worth + torch.where(got, 0., .3 * torch.exp(-best) + .5 * torch.exp(-miss) + .7 * run - .1 * miss.clamp(max=9.))


@unittest.skipUnless(ice(), "needs PyTorch and a C++ compiler")
class ManWhoImagines(unittest.TestCase):
    def setUp(self):
        from research.brain import imagine
        self.b, self.puck, self.aim, self.roles = imagine.small()
        self.calm = np.zeros((10, 12))

    def test_the_moment_is_read_as_this_team_may_know_it(self):
        from research.brain.imagine import Planner
        man, late, aim = Planner(8, 3), self.b.copy(), self.aim.copy()
        late[5, [4, 11]] = 1.5, -2.                             # 0.1 s ago the rival stood there and went to the left
        aim[0], aim[5] = (20, 7), (77, 77)                       # the wrists of a rival are not known
        man.see(4, self.b, late, self.puck, aim, self.roles, np.arange(10) < 5)
        body = man.main.body[0].numpy()
        np.testing.assert_allclose(body[0, :2], self.b[0, [4, 6]], atol=1e-5)
        self.assertAlmostEqual(float(body[5, 0]), 1.3, 5)
        np.testing.assert_allclose(man.main.s["aim"][0, 0].numpy(), (20, 7), atol=1e-4)
        self.assertLess(float(man.main.s["aim"][0, 5].abs().max()), 76)
        self.assertEqual(man.main.t, 4)

    def test_he_goes_to_the_puck_and_gets_it(self):
        from research.brain import imagine
        from research.brain.rink import Rink
        rink, man, held = Rink(1, seed=5), imagine.Planner(64, seed=1), 0
        man.see(0, self.b, self.b, self.puck, self.aim, self.roles, np.arange(10) < 5)
        rink.row.copy_(man.main.row)
        rink.s["here"][:, 5:] = 0                                # nobody else is there
        with mock.patch.object(imagine.Planner, "see", lambda me, n, *_: (me.main.row.copy_(rink.row), setattr(me.main, "t", n))):
            for n in range(60):
                u = man.step(n, self.b, self.b, self.puck, self.aim, rink.touch[0].numpy(), self.roles, 0, self.calm, n == 0)
                self.assertTrue(np.isfinite(u).all() and u.shape == (8,))
                rink.step(torch.tensor(np.r_[u, np.zeros(56)], dtype=torch.float32).view(1, 2, 4, 8))
                gap = float((rink.body[0, 0, 7:10] - rink.puck[0, :3]).norm())
                held = held + 1 if gap < .88 else 0
                if held == 12:
                    break
        self.assertEqual(held, 12, "He did not get a free puck five metres away within two seconds")

    def test_the_compiled_tries_are_those_that_were_judged(self):
        from research.brain.imagine import Planner
        man, near, seen = Planner(64, seed=3), 0, []
        run = man.rink.engine.run

        def both(name, row, all_, plans, ask, worth, seat, parts, ahead, t, seed, noise, bump):
            begin = row.clone()
            run(name, row, all_, plans, ask, worth, seat, parts, ahead, t, seed, noise, bump)
            row.copy_(begin)
            seen.append((worth.clone(), by_hand(man, seat, all_, plans, ask, seed)))

        with mock.patch.object(man.rink.engine, "run", lambda name, *a: both(name, *a) if name == "imagine" else run(name, *a)):
            for k, (x, z, seat) in enumerate([(.5, .8, 0), (.2, -2.6, 0), (1., 3.4, 5), (3., -6.6, 1), (.4, 3.6, 5), (0., -2.2, 0)]):
                puck = np.array([x, .05, z, 1., 0., -2. + k % 3], "f4")
                for n in range(k, k + 2):
                    man.step(n, self.b, self.b, puck, self.aim, np.zeros(10), self.roles, seat, self.calm, True)
        a, b = (torch.cat(v) for v in zip(*seen))
        self.assertGreater(float((b > .9).float().mean()), .02)            # some of them get it, and most do not
        self.assertGreater(float((b < .5).float().mean()), .05)
        self.assertGreater(float(((a - b).abs() < .002).float().mean()), .95)
        self.assertLess(abs(float((a - b).mean())), .01)

    def test_this_machine_plays_the_same_rink(self):
        from research.brain import imagine
        self.assertEqual(imagine.check(), ("cpu", 15))
        with mock.patch.object(imagine, "KNOWN", (9.,) * 15), self.assertRaisesRegex(imagine.Unavailable, "only 0 of 15"):
            imagine.check()
        with mock.patch.object(imagine, "Rink", mock.Mock(side_effect=imagine.Unavailable("no C++ compiler"))), self.assertRaisesRegex(imagine.Unavailable, "needs a C.. compiler .* cuda: no C"):
            imagine.place.__wrapped__()

    def test_the_same_seed_gives_the_same_orders(self):
        from research.brain.imagine import Planner
        say = lambda seed: [Planner(16, 9, seed=seed).step(0, self.b, self.b, self.puck, self.aim, np.zeros(10), self.roles, 5, self.calm, True)]
        np.testing.assert_array_equal(say(3), say(3))


def film(T=40, seed=0):
    """A made-up recording with the arrays of level.py. Nothing in it is physics."""
    g = np.random.default_rng(seed)
    body = g.normal(0, 3, (T, 10, 13)).astype("f4")
    body[..., :2] *= 3
    way = g.uniform(-np.pi, np.pi, (T, 10))
    body[..., 4], body[..., 5], body[..., 6], body[..., 8] = np.sin(way), np.cos(way), g.random((T, 10)), g.random((T, 10))
    puck = g.normal(0, 4, (T, 6)).astype("f4")
    puck[:, 1], puck[:20, [0, 2]] = .05, body[:20, 1, [7, 9]]                       # a man has it for a while
    flag = np.concatenate((g.integers(0, 2, (T, 10, 4)), g.integers(-1, 2, (T, 10, 2)), g.integers(-4, 5, (T, 10, 1))), -1).astype("f4")
    flag[..., 3] = 0
    hit = np.zeros((T - 1, 10), "f4")
    hit[3, 1], hit[25, 6] = .1, .2
    return dict(puck=puck, body=body, flag=flag, hand=g.choice((-1., 1.), 10).astype("f4"), roles=np.array([1, 1, 1, 0, 3, 1, 1, 0, 1, 3]), hit=hit, aim=g.uniform(-60, 60, (T, 10, 2)).astype("f4"))


@unittest.skipUnless(ice(), "needs PyTorch and a C++ compiler")
class SmallNetworks(unittest.TestCase):
    def setUp(self):
        from research.brain import imagine
        self.engine = imagine.rinks(16, "cpu")[1].engine

    def test_a_man_feels_the_same_in_a_mirror_and_from_the_other_side(self):
        from research.brain.minds import felt
        s = film()
        x, held = felt(s, self.engine)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(float(held[10, 1]), 7)                                 # his seventh decision with control after the hit
        m = {k: np.array(v) for k, v in s.items()}
        m["puck"][:, [0, 3]] *= -1
        m["body"][..., [0, 2, 4, 7, 10]] *= -1
        m["flag"][..., [4, 6]] *= -1
        m["aim"][..., 1] *= -1
        m["hand"] *= -1
        np.testing.assert_allclose(felt(m, self.engine)[0], x, atol=1e-5)
        o, turn = {k: np.array(v) for k, v in s.items()}, np.r_[5:10, 0:5]
        o["puck"][:, [0, 2, 3, 5]] *= -1
        o["body"] = o["body"][:, turn]
        o["body"][..., [0, 1, 2, 3, 4, 5, 7, 9, 10, 12]] *= -1
        o |= {k: o[k][:, turn] for k in ("flag", "aim", "hit")} | {k: o[k][turn] for k in ("hand", "roles")}
        np.testing.assert_allclose(felt(o, self.engine)[0][:, np.r_[4:8, 0:4]], x, atol=1e-5)

    def test_the_compiled_network_is_the_one_that_was_learned(self):
        import ctypes
        from research.brain import minds
        torch.manual_seed(0)
        net, x = minds.Mind(), torch.randn(50, minds.FEEL)
        net.mean.normal_()
        net.scale.uniform_(.5, 2)
        torch.nn.init.normal_(net.skip.weight, 0, .1)
        w, y, at = torch.as_tensor(net.row()), torch.zeros(50, minds.SAYS), lambda a: ctypes.c_void_p(a.data_ptr())
        self.assertEqual(self.engine.lib.size_of_feel(), 10000 * minds.FEEL + 10 * minds.MIND)
        self.engine.lib.minds.restype = None
        self.engine.lib.minds(at(w), at(y), 0, 50, at(x))
        np.testing.assert_allclose(y.numpy(), net(x).detach().numpy(), atol=2e-3)

    def test_he_learns_a_simple_rule(self):
        from research.brain import minds
        g = np.random.default_rng(0)
        x = g.normal(0, 1, (4000, minds.FEEL)).astype("f4")
        y = np.zeros((4000, 8), "f4")
        y[:, 0], y[:, 1], y[:, 2], y[:, 6] = np.sign(x[:, 0]), 1, x[:, 1] > 0, x[:, 2]
        net = minds.learn(x, y, np.arange(4000) // 40, np.ones(4000), .05, say=lambda *a, **k: None)
        with torch.no_grad():
            out = net(torch.as_tensor(x))
        self.assertGreater(float((out[:, :3].argmax(1) - 1 == torch.as_tensor(y[:, 0])).float().mean()), .9)
        self.assertLess(float((out[:, 10] - torch.as_tensor(y[:, 6])).abs().mean()), .3)


@unittest.skipUnless(ice(), "needs PyTorch and a C++ compiler")
class BetterThanLink(unittest.TestCase):
    def setUp(self):
        from research.brain import imagine
        self.b, self.puck, self.aim, self.roles = imagine.small()
        self.word = np.array([-1, -1, 0, 0, 1, 2, 33.5, -12.], "f4")

    def say(self, n=1, **more):
        from research.brain.imagine import Better
        man = Better(**dict(dict(tries=24, ahead=12, again=4, times=2, seed=3), **more))
        return man, [man.step(k, self.b, self.b, self.puck, self.aim, np.zeros(10), self.roles, 0, np.zeros((10, 12)), self.word, False, k == 0) for k in range(n)]

    def test_where_nothing_is_better_he_does_what_link_says(self):
        man, said = self.say(7, margin=1e9)
        self.assertTrue(all(np.array_equal(u, self.word) for u in said))
        self.assertEqual([k[-1] for k in man.notes], [False] * 3)               # a plan every third decision
        man, said = self.say(4, margin=-1e9)
        self.assertTrue(all(np.isfinite(u).all() for u in said) and any(not np.array_equal(u, self.word) for u in said))
        self.assertEqual([k[-1] for k in man.notes], [True] * 2)

    def test_nobody_disturbs_a_shot_of_link(self):
        man, _ = self.say(margin=-1e9)
        u = man.step(1, self.b, self.b, self.puck, self.aim, np.zeros(10), self.roles, 0, np.zeros((10, 12)), self.word, True)
        np.testing.assert_array_equal(u, self.word)
        self.assertTrue(man.shooting() and man.now is None)

    def test_the_first_tries_are_link(self):
        man, _ = self.say(margin=-1e9)
        rows = man.rows(0, self.word)
        np.testing.assert_allclose(rows[0, [0, 1, 2, 3, 4, 17, 18, 19, 20, 21, 23]].numpy(), [-1, -1, 0, 0, 1, 3, 2, 1, 33.5, -12, 2])
        self.assertEqual(float(rows[1].abs().sum()), 0)
        old = man.now.clone()
        old[15:18] -= 3
        old[19] -= 3
        if old[17] > 0 or old[18] == 1 and old[19] > 0:
            np.testing.assert_allclose(rows[2].numpy(), old.numpy())            # his last plan, three decisions later

    def test_who_plays_whom(self):
        man, _ = self.say()
        play, often = man.cast(0).view(2, 10).tolist()
        self.assertEqual((play[0], play[5], play[1], play[6]), (0, 1, 0, 2))    # himself, the nearest rival is Link, his mate is too far away to come, the second rival is the house player
        self.assertEqual(often[5], 1)
        self.assertEqual(man.cast(5).view(2, 10).tolist()[0][:2], [1, 0])

    def test_the_seconds_are_counted_as_in_the_exam(self):
        """A try again, step by step, and then the rule of exam.py for the whole film."""
        from research.brain import exam
        from research.brain.imagine import SKATERS, Better
        from research.brain.rink import TIMING
        man, off = Better(tries=16, ahead=60, seed=5, again=1, times=1), []
        for z in (.8, -2.5, 3.6):
            man.step(0, self.b, self.b, np.array([.2, .05, z, 0, 0, -1.], "f4"), self.aim, np.zeros(10), self.roles, 0, np.zeros((10, 12)), self.word, False, True)
            rows, cast = torch.zeros(16, 24), torch.zeros(20, dtype=torch.int32) + 1
            cast[:10] = 0
            g = np.random.default_rng(1)
            rows[:, :15] = man.feet[torch.as_tensor(g.integers(0, 15, 48))].reshape(16, 15)
            rows[:, 15:20] = torch.tensor([20., 40, 60, 1, 60])
            others = torch.zeros(8, 8)
            others[:, 6] = 30
            fate, r = man.play(0, others, rows, cast, 0), man.rink
            r.row[:16].copy_(man.main.row.expand(16, -1))
            u, film_ = torch.zeros(16, 10, 13), []
            u[:, SKATERS, :8] = others
            u[:, [4, 9], :12] = man.main.keeper.act(man.main.puck, man.main.body, man.main.flag, man.main.s["hand"], man.main.roles)[0]
            u[:, 0, 12] = 1
            from research.brain.imagine import stick
            for h in range(60):
                u[:, 0, :5], u[:, 0, 5], u[:, 0, 6:8] = rows[:, 5 * (h // 20):5 * (h // 20) + 5], 0, stick(r, 0, rows[:, 20:22], rows[:, 22])
                r.engine.step(r.row, u, TIMING[h % 3], h, man.seed + 1, r.noise, r.bump)
                film_.append((r.puck[:16].clone(), r.body[:16].clone(), r.flag[:16].clone()))
            puck, body, flag = (torch.stack(v, 1).numpy() for v in zip(*film_))
            for k in range(16):
                runs, _ = exam.spells(puck[k], body[k], flag[k], np.where(self.roles, self.roles, 0))
                off.append(float(fate[k, 0]) - sum((b - a) * (1 if i < 5 else -1) for a, b, i in runs) / 30)
        self.assertLess(np.abs(off).mean(), .05)
        self.assertGreater(np.mean(np.abs(off) < .02), .8)


if __name__ == "__main__":
    unittest.main()
