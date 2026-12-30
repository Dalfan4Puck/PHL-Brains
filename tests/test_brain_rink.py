"""The fast rink has no holes at the net: no puck and no blade goes through the mesh, and every puck over the line from the front is a goal."""

import unittest

try:
    import numpy as np
    import torch
    from research.brain import fast
    from research.brain.rink import Rink
except ImportError:
    torch = None

FRONT, LINE, BAR = 39.84, 40.259, 1.675                                 # the mouth of the net, where the whole puck is over the line, and the bar
OUTLINE = np.array([(1.71, 0), (1.885, .64), (1.89, .87), (1.80, 1.22), (1.73, 1.37), (1.55, 1.57), (1.29, 1.76), (.95, 1.85), (0, 1.88)]) if torch else None


def inside(p, skin=0.):
    """Which places lie in a net, seen from above and under the bar. skin: how far inside at least."""
    x, y, d = np.abs(p[..., 0]) + skin, p[..., 1], np.abs(p[..., 2]) - FRONT
    high = np.clip(y, 0, BAR)
    there = (d > skin) & (y < BAR - skin)
    for (x0, z0), (x1, z1) in zip(OUTLINE, OUTLINE[1:]):
        slim, less = 1 - .09 * high, 1 - .16 * high                     # the mesh leans in
        there &= (x1 - x0) * slim * (d + skin - z0 * less) > (z1 - z0) * less * (x - x0 * slim)
    return there


@unittest.skipUnless(torch, "PyTorch is not installed")
class NetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            Rink(1)
        except fast.Unavailable as e:
            raise unittest.SkipTest(str(e))
        torch.set_num_threads(1)

    def rink(self, puck, places=None, seed=0):
        """Rinks without goalies. places: R, men, 2 where skaters stand, the first half of them red."""
        n = len(puck)
        body, roles = np.zeros((n, 10, 13)), np.zeros((n, 10), int)
        body[:, :, 5] = 1
        if places is None:
            places = np.zeros((n, 1, 2))
        slots = [0, 5, 1, 6][:places.shape[1]]
        turn = np.random.default_rng(seed).uniform(-np.pi, np.pi, (n, len(slots)))
        for i, slot in enumerate(slots):
            roles[:, slot] = i // 2 + 1
            body[:, slot, :2] = places[:, i]
            body[:, slot, 4], body[:, slot, 5] = np.sin(turn[:, i]), np.cos(turn[:, i])
            body[:, slot, 7], body[:, slot, 8], body[:, slot, 9] = places[:, i, 0] + 1.2 * np.sin(turn[:, i]), .05, places[:, i, 1] + 1.2 * np.cos(turn[:, i])
        rink = Rink(n, noise=False)
        rink.reset(np.arange(n), dict(puck=puck, body=body, body3=body, flag=np.zeros((n, 10, 7)), hand=np.ones((n, 10)), roles=roles))
        return rink, np.array(slots)

    def shots(self, start, n=2000, decisions=150):
        """Pucks shot from there at the net. Returns where they end, the goals, the ends of the ice, and the largest gain of energy in a decision."""
        rng = np.random.default_rng(7)
        end, side = rng.choice([-1., 1.], n), rng.choice([-1., 1.], n)
        a = np.stack(start(rng, n, side), 1)
        b = np.stack((rng.uniform(-1.7, 1.7, n), rng.uniform(0, 1.9, n), rng.uniform(39.9, 41.5, n)), 1)
        v = (b - a) / np.linalg.norm(b - a, axis=1)[:, None] * rng.uniform(2, 45, n)[:, None]
        a[:, 2] *= end
        v[:, 2] *= end
        rink, _ = self.rink(np.concatenate((a, v), 1))
        keys, still = np.zeros((n, 2, 4, 8)), np.zeros((n, 2, 12))
        energy, gain = None, 0.
        for _ in range(decisions):
            rink.step(keys, goalies=still)
            p = rink.puck.numpy().astype(float)
            now = .5 * (p[:, 3:] ** 2).sum(1) + 9.81 * p[:, 1]
            if energy is not None:
                gain = max(gain, (now - 1.02 * energy)[(rink.goal == 0).numpy()].max())
            energy = now
        return p, rink.goal.numpy(), end, gain

    def test_no_puck_comes_through_the_mesh(self):
        for name, start in dict(
                side=lambda g, n, s: (s * g.uniform(2.3, 7, n), g.uniform(.076, 1.6, n), g.uniform(40, 42, n)),
                back=lambda g, n, s: (g.uniform(-3, 3, n), g.uniform(.076, 1.8, n), g.uniform(42.2, 45, n)),
                above=lambda g, n, s: (g.uniform(-2.2, 2.2, n), g.uniform(2.2, 4, n), g.uniform(40, 42, n))).items():
            with self.subTest(name):
                p, goal, _, gain = self.shots(start)
                self.assertTrue(np.isfinite(p).all())
                self.assertEqual(int((goal != 0).sum()), 0)
                self.assertEqual(int(inside(p).sum()), 0)
                self.assertEqual(int((p[:, 1] > 1.6).sum()), 0, "a puck lies on the roof")
                self.assertLess(gain, .5)

    def test_pucks_over_the_line_are_goals(self):
        p, goal, end, gain = self.shots(lambda g, n, s: (g.uniform(-6, 6, n), g.uniform(.076, 1.6, n), g.uniform(33, 39, n)))
        deep = inside(p) & (np.abs(p[:, 2]) > LINE)
        self.assertGreater((goal != 0).mean(), .7)
        self.assertTrue((goal[goal != 0] == end[goal != 0]).all())      # red attacks +z
        self.assertEqual(int((deep & (goal == 0)).sum()), 0)
        self.assertLess(gain, .5)

    def around(self, rng, n, men):
        """Places beside and behind the nets."""
        end, side = rng.choice([-1., 1.], (n, 1)), rng.choice([-1., 1.], (n, men))
        beside = rng.random((n, men)) < .5
        x = np.where(beside, side * rng.uniform(2.2, 3.4, (n, men)), rng.uniform(-2.2, 2.2, (n, men)))
        z = np.where(beside, rng.uniform(40.3, 42.2, (n, men)), rng.uniform(42.1, 43.6, (n, men)))
        return np.stack((x, z * end), -1), end[:, 0]

    def play(self, rink, slots, rng, decisions):
        """Wild play: new keys and aims every five decisions. Yields after every decision."""
        n = len(rink.goal)
        still = np.zeros((n, 2, 12))
        for t in range(decisions):
            if t % 5 == 0:
                u = np.zeros((n, 2, 4, 8))
                u[..., :2] = rng.integers(-1, 2, (n, 2, 4, 2))
                u[..., 2:5] = rng.random((n, 2, 4, 3)) < (.5, .1, .1)
                u[..., 5:] = rng.uniform((-40, 5, -110), (40, 60, 110), (n, 2, 4, 3))
            rink.step(u, goalies=still)
            yield t

    def test_no_blade_goes_through_the_mesh(self):
        rng, n = np.random.default_rng(3), 1500
        places, _ = self.around(rng, n, 2)
        rink, slots = self.rink(np.tile([0, .076, 0, 0, 0, 0], (n, 1)), places)
        tips = [rink.body[:, slots, 7:10].numpy().astype(float)] + [rink.body[:, slots, 7:10].numpy().astype(float) for _ in self.play(rink, slots, rng, 20)]
        tips = np.stack(tips, 2)                                        # R, men, decisions, 3
        behind = (np.abs(tips[..., 2]).min(2) > FRONT + .7) & (tips[..., 1].max(2) < BAR - .2) & ~inside(tips[:, :, 0])
        self.assertGreater(int(behind.sum()), 300)                      # these never came near the mouth or the bar
        self.assertEqual(int((inside(tips, .02).any(2) & behind).sum()), 0)

    def test_no_goal_from_behind(self):
        rng, n = np.random.default_rng(4), 1500
        places, end = self.around(rng, n, 4)
        spot, _ = self.around(rng, n, 1)
        spot = np.stack((spot[:, 0, 0], np.full(n, .076), np.abs(spot[:, 0, 1]) * end), 1)
        rink, slots = self.rink(np.concatenate((spot, np.zeros((n, 3))), 1), places)
        least, touched = np.abs(spot[:, 2]), np.zeros(n, bool)
        for _ in self.play(rink, slots, rng, 45):
            p = rink.puck.numpy().astype(float)
            least = np.minimum(least, np.abs(p[:, 2]))
            touched |= (rink.touch.numpy() > .001).any(tuple(range(1, rink.touch.ndim)))
        behind = least > FRONT + .3                                     # these pucks never came to the front of the net
        self.assertGreater(int((behind & touched).sum()), 300)
        self.assertEqual(int(((rink.goal.numpy() != 0) & behind).sum()), 0)
        self.assertEqual(int((inside(p) & behind).sum()), 0)
        self.assertTrue(np.isfinite(p).all())
        self.assertLess(np.abs(p[:, 0]).max(), 22.6)
        self.assertLess(np.abs(p[:, 2]).max(), 45.85)


if __name__ == "__main__":
    unittest.main()
