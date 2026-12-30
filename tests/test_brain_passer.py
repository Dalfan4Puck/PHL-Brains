"""The part that proposes a pass: it reads the senses right, both sides alike, and never proposes nonsense."""
import unittest
from pathlib import Path

try:
    import numpy as np
    from research.brain import passer
except ModuleNotFoundError:
    np = None
try:
    import torch
except ModuleNotFoundError:
    torch = None


def moments(n=60, seed=0):
    """Made-up moments: the puck lies at the blade of red's row 2, red's row 3 is empty. The state of the contract, and the same with the sides swapped."""
    rng = np.random.default_rng(seed)
    b, p, a = np.zeros((n, 10, 13), "f4"), np.zeros((n, 6), "f4"), rng.uniform(0, 6.28, (n, 10))
    b[..., 0], b[..., 1], b[..., 2:4], b[..., 6] = rng.uniform(-12, 12, (n, 10)), rng.uniform(-37, 37, (n, 10)), rng.normal(0, 3, (n, 10, 2)), 1
    b[..., 4], b[..., 5] = np.sin(a), np.cos(a)
    b[..., 7], b[..., 9] = b[..., 0] + 1.2 * b[..., 4], b[..., 1] + 1.2 * b[..., 5]
    p[:, [0, 2]], p[:, [3, 5]] = b[:, 2, [7, 9]] + .1, b[:, 2, 2:4]
    roles = np.tile([1, 2, 2, 0, 3, 1, 2, 2, 2, 3], (n, 1))
    swap = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
    turn = lambda x, which: x * np.where(np.isin(np.arange(x.shape[-1]), which), -1, 1).astype("f4")
    return (p, b, roles), (turn(p, [0, 2, 3, 5]), turn(b, [0, 1, 2, 3, 4, 5, 7, 9, 10, 12])[:, swap], roles[:, swap])


def senses(p, b, roles):
    from research.brain.see import look
    f = lambda x: torch.tensor(np.asarray(x, "f4"))
    n, still = len(p), np.zeros((len(p), 10, 7))
    return look(f(p), f(b), f(still), f(np.ones((n, 10))), torch.tensor(roles.copy()), f(b), f(still), torch.zeros(n), torch.zeros(n)).numpy()


@unittest.skipIf(np is None or torch is None or not passer.FILE.is_file(), "needs NumPy, PyTorch and the weights")
class Pass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.red, cls.blue = moments()
        cls.obs, cls.other = senses(*cls.red)[:, 0], senses(*cls.blue)[:, 1]

    def test_the_senses_give_the_rink_back(self):
        p, b, _ = self.red
        seat, puck, move, men, pace, face, tips, here, real, _ = passer.scene(self.obs)
        self.assertTrue((seat == 2).all())
        self.assertTrue((here == [True, True, True, False]).all() and real.all())
        for ours, true in ((puck, p[:, [0, 2]]), (move, p[:, [3, 5]]), (men[:, :3], b[:, :3, :2]), (pace[:, :3], b[:, :3, 2:4]), (face[:, :3], b[:, :3, 4:6]), (tips[:, :3], b[:, :3][..., [7, 9]])):
            np.testing.assert_allclose(ours, true, atol=2e-3)
        # the rivals come sorted by distance and are moved on by a tenth of a second
        there = b[:, 5:9, :2] + passer.LATE * b[:, 5:9, 2:4]
        self.assertLess(np.linalg.norm(men[:, 4:, None] - there[:, None], axis=-1).min(2).max(), .01)

    def test_both_sides_get_the_same_answer(self):
        a, b = passer.many(self.obs), passer.many(self.other)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], atol=1e-3)

    def test_a_proposal_makes_sense(self):
        a = passer.many(self.obs)
        there = a["speed"] > 0
        self.assertFalse(there[:, 2:].any())                          # not to himself, not to an empty row
        self.assertTrue(((a["chance"] >= 0) & (a["chance"] < 1) & (a["arrive"] >= 0) & (a["arrive"] <= 1)).all())
        self.assertTrue((a["chance"][~there] == 0).all() and np.isfinite(a["gain"]).all())
        self.assertTrue((a["chance"][a["gain"] <= 0] == 0).all())      # never where keeping the puck is worth as much
        more = passer.many(self.obs, least=-99.)["chance"]
        self.assertTrue((more >= a["chance"]).all() and (more[there] > 0).all())
        aim = np.linalg.norm(a["point"] - self.obs[..., 11:13], axis=-1)[there]
        self.assertLess(aim.max(), 25)                                # where he can be when the puck comes

    def test_a_shift(self):
        line = passer.Passer()
        call = line.step(self.obs[0])
        self.assertEqual(call["seat"], 2)
        self.assertIn(call["mate"], (0, 1))
        self.assertEqual(set(call), {"seat", "mate", "chance", "speed", "arrive", "gain", "point", "all"})
        far = self.obs[0].copy()
        far[:, 40] = 0                                                # the puck is on nobody's stick
        self.assertIsNone(line.step(far))
        alone = self.obs[0].copy()
        alone[[0, 1]] = 0                                             # no mate on the ice
        self.assertIsNone(line.step(alone))


if __name__ == "__main__":
    unittest.main()
