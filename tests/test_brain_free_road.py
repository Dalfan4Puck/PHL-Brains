"""free_road.py: people's ways to the net on a free road, as a lesson of their own."""
import unittest
from types import SimpleNamespace

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


def book(tracks, people=(True,)):
    """A small Corpus: tracks T,2 of the puck, one stretch each. The man in slot 0 has it all the time, an opponent (slot 5) stands far behind him."""
    from research.brain import corpus
    from phl_brains.ctu.geometry import NET
    many = [len(t) for t in tracks]
    puck, body = np.zeros((sum(many), 6), "f4"), np.zeros((sum(many), 10, 13), "f4")
    puck[:, [0, 2]] = np.concatenate(tracks)
    body[:, 0, :2] = puck[:, [0, 2]]
    body[:, 5, 1] = -20
    edges = np.cumsum([0, *many])
    b = SimpleNamespace(device=torch.device("cpu"), ticks=int(edges[-1]), puck=torch.from_numpy(puck), body=torch.from_numpy(body), steps=dict(puck=torch.ones(6), body=torch.ones(13)),
                        start=torch.from_numpy(edges[:-1]), stop=torch.from_numpy(edges[1:]), stretch=torch.repeat_interleave(torch.arange(len(many)), torch.tensor(many)),
                        roles=torch.tensor([[1, 0, 0, 0, 0, 1, 0, 0, 0, 0]] * len(many)), owner=torch.zeros(int(edges[-1]), dtype=torch.int8), last=torch.arange(int(edges[-1]), dtype=torch.int32),
                        people=torch.tensor(list(people) * (len(many) // len(people))))
    b.holder = lambda tick, begin: corpus.Corpus.holder(b, tick, begin)
    return b, NET


def track(speed, T=200, z=8.):
    """Straight at the net from z on, metres a second."""
    return np.stack([np.zeros(T), np.minimum(z + speed * np.arange(T) / 30, 30)], 1)


@unittest.skipUnless(torch, "PyTorch is needed")
class Ways(unittest.TestCase):
    def test_who_goes_and_who_stands(self):
        from research.brain import free_road as ways
        b, _ = book([track(5), track(0), track(.5)])
        at, s, who, ok, speed = ways.find(b)
        self.assertEqual((at - b.start[s]).tolist(), [14, 14, 14])
        self.assertEqual((s.tolist(), who.tolist(), ok.tolist()), ([0, 1, 2], [0, 0, 0], [True, False, False]))
        np.testing.assert_allclose(speed.numpy(), [5, 0, .5], atol=.01)

    def test_a_man_on_the_line_or_a_lost_puck_is_no_free_road(self):
        from research.brain import free_road as ways, learn
        b, _ = book([track(5)])
        b.body[:, 5, 1] = 34                                    # he stands on the line
        self.assertEqual(len(ways.find(b)[0]), 0)
        b, _ = book([track(5)])
        b.owner[40:] = 5                                        # they get it on the way
        self.assertEqual(ways.find(b)[3].tolist(), [False])
        b, _ = book([track(5)], people=(False,))                # a bot's game
        self.assertEqual(len(ways.find(b)[0]), 0)
        self.assertIsNone(ways.good(b))
        self.assertIsNone(ways.good(learn.Toy()))               # a small test without any game

    def test_blue_goes_the_other_way(self):
        from research.brain import free_road as ways
        b, _ = book([track(5)])
        b.puck[:, 2] *= -1
        b.body[:, [0, 5]] = b.body[:, [5, 0]]
        b.body[:, 5, 1] *= -1
        b.body[:, 0, 1] *= -1
        b.owner[:] = 5
        at, _, who, ok, speed = ways.find(b)
        self.assertEqual((at.tolist(), who.tolist(), ok.tolist()), ([14], [5], [True]))
        self.assertAlmostEqual(float(speed[0]), 5, places=1)

    def test_the_same_road_as_in_helper(self):
        """The rule of one shift (stale.roads) and that of a whole Corpus say the same."""
        from research.brain import free_road as ways, stale
        T = 260
        rng, many = np.random.default_rng(0), 0
        for _ in range(6):
            line = np.cumsum(rng.normal(0, .12, (T, 2)) + [0, .05], 0) + [0, 3]
            b, _ = book([line])
            b.body[:, 5, :2] = torch.from_numpy((line + [0, 8] + np.cumsum(rng.normal(0, .15, (T, 2)), 0)).astype("f4"))
            mine = np.flatnonzero(ways.free(b, 0, T).numpy() == 0)
            body = np.concatenate([np.zeros((3, 10, 13)), b.body.numpy()])
            body[3:, 0, [7, 9]], body[3:, 5, [7, 9]] = line, 90         # the blade at the puck, the other one far away
            body[3:, [1, 2, 3, 4, 6, 7, 8, 9], 7] = 90
            whole = np.flatnonzero(stale.roads(b.puck.numpy(), body, np.zeros((T + 3, 10, 7)), b.roles[0].numpy())[:, 0, 0])
            runs = [r for r in np.split(mine, np.flatnonzero(np.diff(mine) > 1) + 1) if len(r) >= ways.HALF]
            self.assertEqual(whole.tolist(), np.concatenate(runs).tolist() if runs else [])
            many += len(whole) and len(whole) < T
        self.assertGreater(many, 1)

    def test_the_man_on_the_road_speaks_as_our_teacher(self):
        """Half of the windows begin from a slow start. The words of the man count under our two names while he has the puck, all others keep theirs."""
        from research.brain import free_road as ways, learn, net
        tracks = [track(5), track(5), track(5), track(5), np.concatenate([track(0, 20), track(6, 180)])]
        b, _ = book(tracks)
        b.owner[b.start[4] + 90:b.stop[4]] = 6                  # there the other team gets it after three seconds
        found = ways.good(b)
        self.assertEqual((len(found[0]), found[3], int(found[1][0])), (5, 1, 4))
        n, T, seen = 4000, 48, []
        b.window = lambda at, s, weight, T, flip: seen.append((at, s, weight))
        old, learn.unpack = learn.unpack, lambda _: SimpleNamespace(mask=torch.ones(T, 2 * n, 4, dtype=torch.bool), who=torch.full((2 * n, 4), 7), luck=1)
        try:
            x = ways.lesson(b, found, n, T, np.random.default_rng(1))
        finally:
            learn.unpack = old
        at, s, weight = seen[0]
        self.assertAlmostEqual(float((s == 4).float().mean()), .6, delta=.03)
        self.assertTrue(bool((at >= b.start[s] + 3).all() and (at + T <= b.stop[s]).all() and (weight == 1).all()))
        his, ours = x.who[::2, 0], [net.WHO.index("Brain") + 3 * net.LUCK, net.WHO.index("teacher")]
        self.assertEqual(sorted(set(his.tolist())), sorted(ours))
        self.assertAlmostEqual(float((his == ours[0]).float().mean()), .5, delta=.03)
        self.assertTrue(bool((x.who[1::2] == 7).all() and (x.who[::2, 1:] == 7).all() and x.luck is None))
        mask, tick = x.mask[:, ::2, 0].T, at[:, None] + torch.arange(T)
        self.assertTrue(bool((mask == ((s[:, None] < 4) | (tick - b.start[4] < 90))).all()))
        self.assertTrue(bool(x.mask[:, 1::2].all() and x.mask[:, ::2, 1:].all()))


if __name__ == "__main__":
    unittest.main()
