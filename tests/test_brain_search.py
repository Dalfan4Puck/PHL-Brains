"""research/brain/search.py in WORLD's rink: does the search find the puck, does it change nothing, and do the last layers learn what it says?"""

import copy
import unittest

try:
    import torch
    from research.brain import net, search, selfplay
    from research.brain.rink import Rink
    ready = hasattr(Rink, "look")                                       # older rinks have no compiled senses
except ImportError:
    ready = False


def start(n, puck=(0., 4.), speed=0., slide=(0., 0.)):
    """n rinks with one red skater in the middle who looks along the ice, and a puck."""
    s = dict(puck=torch.zeros(n, 6), body=torch.zeros(n, 10, 13), flag=torch.zeros(n, 10, 7), hand=torch.ones(n, 10).long(), roles=torch.zeros(n, 10).long())
    s["puck"][:, 0], s["puck"][:, 1], s["puck"][:, 2] = puck[0], .08, puck[1]
    s["puck"][:, 3], s["puck"][:, 5] = slide
    s["body"][:, 0, 3], s["body"][:, 0, 5], s["roles"][:, 0] = speed, 1., 1
    s["body"][:, 0, 7:10] = torch.tensor((.6, .05, 1.2))
    return s


@unittest.skipUnless(ready, "PyTorch or the compiled rink is not here")
class SearchTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def play(self, n, seconds=3., searching=True, **more):
        rink, ask, find = Rink(n, "cpu", 3), selfplay.Loose(n, "cpu"), search.Search(Rink, n, 48, 24, 5, seed=4)
        rink.reset(torch.arange(n), dict(start(n, **more), remaining=torch.full((n,), 20.)))
        who, yes, still = torch.zeros(n).long(), torch.zeros(n).bool(), torch.zeros(n, 2, 4, 8)
        for t in range(int(seconds * selfplay.HZ)):
            orders = still.clone()
            if searching:
                if t % 5 == 0:
                    before = {k: v.clone() for k, v in (("row", rink.row), ("puck", rink.puck), ("body", rink.body))}
                    plan = find(rink, ask, who, still)
                    self.assertTrue(all(torch.equal(v, getattr(rink, k)) for k, v in before.items()))      # it only tries
                orders[:, 0, 0] = search.order(rink, who, plan)
            rink.step(orders)
            yes |= ask(rink) > 0
        return int(yes.sum())

    def test_it_gets_a_puck_that_nobody_else_gets(self):
        """A puck four metres ahead, and one that slides across. Somebody who does nothing never has it."""
        for more in (dict(puck=(.5, 4.)), dict(puck=(-3., 5.), slide=(2., 0.))):
            self.assertEqual(self.play(6, searching=False, **more), 0)
            self.assertGreaterEqual(self.play(6, **more), 4)

    def test_the_last_layers_learn_it_and_the_rest_stays(self):
        torch.manual_seed(1)
        first = net.Brain(**net.SHAPES["small"]).eval()
        wide, rng = first.pick[0][0].normalized_shape[0], torch.Generator().manual_seed(2)
        z = torch.randn(3000, wide, generator=rng)
        z[:, 0] = 3.                                                    # the moments of the lesson have something of their own
        lessons = dict(thought=z, tokens=torch.zeros(3000, 4).long() + torch.tensor((3, 7, 11, 2)), sure=torch.full((3000,), 1.5),
                       shift=torch.arange(3000) // 10, other=torch.randn(1000, wide, generator=rng) * torch.tensor([0.] + [1.] * (wide - 1)))
        said, brain = [], copy.deepcopy(first)
        brain = search.learn(brain, first, lessons, lessons["other"][:200], seconds=6., rate=3e-3, batch=256, says=said.append)
        with torch.no_grad():
            told = lessons["tokens"][:50]
            chance = lambda b: sum(t.gather(-1, told[:, k:k + 1]).mean() for k, t in enumerate(b.scores(z[:50], told)))
            self.assertGreater(float(chance(brain) - chance(first)), 2.)
        for (name, a), b in zip(first.named_parameters(), brain.parameters()):
            if name.split(".")[0] not in ("pick", "after"):
                self.assertTrue(torch.equal(a, b), name)
        self.assertLess(float(said[-1].split("moved by ")[1]), .3)

    def test_only_what_is_better_than_his_own_choice(self):
        """He comes with 5 m/s, the puck lies five metres ahead. Who likes to brake shall like something else. Who drives at it already shall stay as he is."""
        n = 6
        rink, ask, still = Rink(n, "cpu", 3), selfplay.Loose(n, "cpu"), torch.zeros(n, 2, 4, 8)
        rink.reset(torch.arange(n), dict(start(n, puck=(.6, 5.), speed=5.), remaining=torch.full((n,), 20.)))
        find, who = search.Search(Rink, n, 64, 24, 5, seed=4), torch.zeros(n).long()
        code = net.encode(torch.tensor([[0., 0, 0, 0, 1, 0, 0, 0], [0., 1, 1, 0, 0, 0, 0, 0]]))[:, 0]           # brake, drive
        for key, low, high in ((code[0], 0., .5), (code[1], .8, 1.)):
            logp = torch.full((n, net.SIZES[0]), .02 / (net.SIZES[0] - 1)).log()
            logp[:, key] = torch.tensor(.98).log()
            find.last = None
            own = torch.cat((key.expand(n, 1), torch.zeros(n, 3).long()), 1)
            plan, like, stick = find.compare(rink, ask, who, still, logp, own)
            self.assertTrue(torch.allclose(like.sum(-1), torch.ones(n), atol=1e-4))
            self.assertTrue(low <= float(like[:, key].mean()) <= high, float(like[:, key].mean()))

    def test_the_gate_asks_for_both(self):
        table = lambda yes, late: {"1v1": [yes // 2, 0, 50, late // 2, 0, 20, 0., 0.], "2v2": [yes - yes // 2, 0, 50, late - late // 2, 0, 20, 0., 0.]}
        for after, says in ((table(20, 8), True), (table(20, 7), False), (table(19, 20), False)):
            self.assertEqual(search.gate(table(10, 4), after)[2], says)


if __name__ == "__main__":
    unittest.main()
