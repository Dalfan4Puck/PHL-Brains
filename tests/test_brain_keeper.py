"""The goalie of the fast rink: legal commands, the same goalie at both ends, and rinks that do not disturb each other."""
import unittest

try:
    import torch
except ImportError:
    torch = None


def moment(n, seed=0):
    """n made-up situations in the shapes of research/brain/README.md"""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g) * 2 - 1
    puck = torch.cat((r(n, 1) * 20, r(n, 1).abs(), r(n, 1) * 44, r(n, 3) * torch.tensor([15., 3, 25])), 1)
    turn = r(n, 10) * 3.14
    place = torch.stack((r(n, 10) * 18, r(n, 10) * 40), -1)
    place[:, 4], place[:, 9] = torch.stack((r(n), -38.5 + r(n)), -1), torch.stack((r(n), 38.5 + r(n)), -1)
    tip = torch.stack((place[..., 0] + turn.sin(), 0 * turn + .08, place[..., 1] + turn.cos()), -1)
    body = torch.cat((place, r(n, 10, 2) * 4, torch.stack((turn.sin(), turn.cos()), -1), r(n, 10, 1).abs(), tip, r(n, 10, 3) * 5), -1)
    roles = torch.where(torch.arange(10) % 5 == 4, 3, (r(n, 10) > -.4).long())
    here = (roles > 0)[..., None]
    return dict(puck=puck, body=body * here, flag=(r(n, 10, 7) > .5) * 1. * here, hand=torch.where(r(n, 10) > 0, 1., -1.), roles=roles, turn=r(n, 10), lateral=r(n, 10) * .5,
                dashed=r(n, 10).abs() * 9, aim=torch.stack((r(n, 10) * 30 + 30, r(n, 10) * 80), -1))


def other_end(m):
    """The same moment seen from the other end: red is blue and blue is red."""
    swap = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
    out = {k: v if k == "puck" else v[:, swap] for k, v in m.items()}
    out["puck"] = m["puck"] * torch.tensor([-1., 1, -1, -1, 1, -1])
    out["body"] = out["body"] * torch.tensor([-1., -1, -1, -1, -1, -1, 1, -1, 1, -1, -1, 1, -1])
    return out


@unittest.skipIf(torch is None, "needs PyTorch")
class Goalie(unittest.TestCase):
    def setUp(self):
        from research.brain import keeper
        torch.manual_seed(0)
        self.k = keeper
        self.net = keeper.Copy() if not keeper.FILE.exists() else keeper.load()

    def play(self, moments, n, reset=None):
        k = self.k.Keeper(n, file=self.net)
        k.reset(torch.ones(n, dtype=torch.bool))
        out = []
        for i, m in enumerate(moments):
            if reset and i == reset[0]:
                k.reset(reset[1])
            out.append(k.act(**m))
        return out

    def test_commands(self):
        for u in self.play([moment(64, s) for s in range(3)], 64):
            self.assertEqual(tuple(u.shape), (64, 2, 12))
            low, high = torch.tensor([-1., -1, 0, 0, 0, 0, -25, -92.5, 0, 0, -1, -1]), torch.tensor([1., 1, 1, 1, 1, 2, 80, 92.5, 1, 1, 1, 1])
            self.assertTrue(bool(((u >= low) & (u <= high)).all()))
            keys = u[..., [0, 1, 2, 3, 4, 5, 8, 9, 10, 11]]
            self.assertTrue(torch.equal(keys, keys.round()))

    def test_both_ends(self):
        m = [moment(64, s) for s in range(3)]
        for a, b in zip(self.play(m, 64), self.play([other_end(x) for x in m], 64)):
            self.assertLess(float((a - b[:, [1, 0]]).abs().max()), 2e-3)

    def test_one_rink_begins_anew(self):
        m = [moment(8, s) for s in range(4)]
        rows = torch.tensor([False, True] + [False] * 6)
        plain, again, short = self.play(m, 8), self.play(m, 8, (2, rows)), self.play(m[2:], 8)
        for a, b, c in zip(plain[2:], again[2:], short):
            self.assertTrue(torch.equal(a[~rows], b[~rows]))
            self.assertLess(float((b[rows] - c[rows]).abs().max()), 1e-4)

    def test_boxes(self):
        b = torch.tensor(self.k.BOXES)
        self.assertEqual(tuple(b.shape), (2, 4, 2, 3))
        self.assertTrue(bool((b[:, :, 1] > 0).all()))


if __name__ == "__main__":
    unittest.main()
