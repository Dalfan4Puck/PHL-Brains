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

    def test_the_same_seed_gives_the_same_orders(self):
        from research.brain.imagine import Planner
        say = lambda seed: [Planner(16, 9, seed=seed).step(0, self.b, self.b, self.puck, self.aim, np.zeros(10), self.roles, 5, self.calm, True)]
        np.testing.assert_array_equal(say(3), say(3))


if __name__ == "__main__":
    unittest.main()
