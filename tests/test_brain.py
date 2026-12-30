"""The parts of research/brain fit together. The picture that the brain sees is the one of the hook."""

import unittest

try:
    import numpy as np
    import torch
    from phl_brains import FIELDS
    from research.brain import see
except ImportError:
    torch = None


@unittest.skipUnless(torch, "PyTorch is not installed")
class SeeTests(unittest.TestCase):
    def scene(self, rng, there):
        """A made up moment in the format of a match tape: ten players with 48 numbers and the puck."""
        b = np.zeros((10, 48), "f4")
        for i in np.flatnonzero(there):
            turn, tilt = rng.uniform(-np.pi, np.pi), rng.normal(size=4)
            b[i, :4] = 1 if i < 5 else -1, rng.choice([-1, 1]), i % 5 == 4, rng.random() < .1
            b[i, 4:7] = rng.uniform(-14, 14), .1, rng.uniform(-40, 40)
            b[i, 7:11] = 0, np.sin(turn / 2), 0, np.cos(turn / 2)
            b[i, 11:14], b[i, 17], b[i, 19:22] = rng.normal(0, 4, 3), rng.random(), rng.integers(0, 2, 3)
            b[i, 22:25], b[i, 25:29] = b[i, 4:7] + rng.normal(0, .8, 3), tilt / np.linalg.norm(tilt)
            b[i, 29:35] = rng.normal(0, 3, 6)
        return b, np.r_[rng.uniform(-14, 14), rng.uniform(0, 1), rng.uniform(-40, 40), rng.normal(0, 8, 3)].astype("f4")

    def test_same_as_the_hook(self):
        from research.teamplay import observe
        rng = np.random.default_rng(0)
        now, old, pucks, roles, want = [], [], [], [], []
        for k in range(240):
            line = [1 + rng.integers(4), rng.integers(5)][:: rng.choice([-1, 1])] if k else [4, 4]
            role = np.zeros(10, "i4")
            for side, n in enumerate(line):
                role[side * 5 + rng.permutation(4)[:n]] = rng.integers(1, 3, n)
                role[side * 5 + 4] = 3 * (rng.random() < .8)
            (a, puck), (b, _) = self.scene(rng, role > 0), self.scene(rng, role > 0)
            b[:, 1:3] = a[:, 1:3]
            if k % 2:                           # somebody has the puck, or nearly: it is at his blade, about as fast as he is
                body = see.compact(a[None])[0][0]
                man = body[min(np.flatnonzero((role > 0) & (role < 3)), key=lambda i: abs(body[i, 8]))]     # the blade nearest to the ice
                puck = np.r_[man[7:10] + rng.normal(0, .45, 3), rng.normal(0, 4, 3)].astype("f4")
                puck[1], puck[[3, 5]] = abs(puck[1]), puck[[3, 5]] + man[2:4]
            want.append([observe(a, b, puck, role, side, 100, 900)[0] for side in (0, 1)])
            now.append(a), old.append(b), pucks.append(puck), roles.append(role)
        (body, flag, hand), (body3, flag3, _) = (see.compact(np.array(x)) for x in (now, old))
        t = torch.from_numpy
        seen = see.look(t(np.array(pucks)), t(body), t(flag), t(hand), t(np.array(roles)), t(body3), t(flag3), 100 / 30, 800 / 30)
        miss, control = np.abs(seen.numpy() - np.array(want)), np.array(want)[..., FIELDS.index("close_control")]
        self.assertGreater(control.sum(), 30)
        self.assertLess(miss.max(), 2e-3, np.unravel_index(miss.argmax(), miss.shape))


if __name__ == "__main__":
    unittest.main()
