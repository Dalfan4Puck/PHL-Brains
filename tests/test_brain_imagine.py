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


if __name__ == "__main__":
    unittest.main()
