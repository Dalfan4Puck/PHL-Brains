"""python -m unittest benchmarks.pond.test_pond"""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from phl_brains.ctu import assets, openings
    from . import bodies, fit, hands, ice

try:
    import torch
except ImportError:
    torch = None


def alone(x, v, steps, **more):
    """Pucks without skaters."""
    puck, n = ice.Puck(x, v), len(x)
    nothing = np.zeros((n, 1, steps, ice.DIM)), np.zeros((n, 1, 9)), np.zeros((n, 1, 3)), np.zeros((n, 1, 3)), np.zeros((n, 1))
    return puck.step(*nothing, **more)


@unittest.skipIf(np is None, "Requires NumPy")
class PondTests(unittest.TestCase):
    def test_free_puck(self):
        path = alone([[0, .076, 0]], [[0, 0, 10.]], 100)["path"][0]
        self.assertAlmostEqual(path[-1, 5], 10 * .997 ** 100)
        self.assertAlmostEqual(path[-1, 1], .076)

    def test_boards_and_goal(self):
        out = alone([[22.1, .076, 0], [0, .076, 40], [3, .076, 38]], [[10, 0, 0], [0, 0, 20.], [0, 0, 20]], 5)
        self.assertLess(out["path"][0, -1, 3], -1.5)        # comes back with about a fifth of its speed
        self.assertGreater(out["path"][0, -1, 3], -2.2)
        self.assertEqual(out["goal"].tolist(), [0, 1, 0])

    def test_real_blow(self):
        """Tape gather-1v1, sixth leg: in the first 10 ms Rush lifts the puck from (-1.07, 8.87) to (-1.69, 9.48) m/s."""
        start = openings.schedule(["D03"], "1v1-g")[0]
        man = bodies.Body(start.b[-1, 0], (40.77364, 25.535818))
        man.move(np.zeros(12), (1, 39.9245, 25.682726), 3)
        puck = ice.Puck([start.f[-1, 4:7]], [start.f[-1, 7:10]])
        pose, y1, y2 = (a[None, None].copy() for a in (man.pose, man.y1, man.y2))
        out = puck.step(man.plan(ice.load()["SPRING"])[None, None, :1], pose, y1, y2, np.ones((1, 1)))
        self.assertGreater(out["impulse"].sum(), .4)
        np.testing.assert_allclose(puck.v[0, [0, 2]], [-1.693, 9.476], atol=.4)
        self.assertAlmostEqual(np.linalg.norm(out["blades"][0, 0, 0, [9, 11]]), 11.11, delta=.4)

    def test_measured_contacts(self):
        got = fit.score(fit.table("contact", 0), ice.load(), echo=False)
        self.assertGreater(got["right"], .83)
        self.assertGreater(got[33]["same"], .95)            # after a third of a second it agrees with the game on kept or lost
        self.assertLess(abs(got[33]["real"] - got[33]["pond"]), .03)

    def test_busy_hands(self):
        """The recorded solo drill: our rules give its own counts, and the rebuilt launch meets its first step."""
        seen, wrist = hands.recording()
        crossed = hands.sides(seen)
        self.assertEqual(((crossed >= 1).sum(), (crossed >= 2).sum(), len(wrist)), (127, 119, 128))
        for j in range(8):
            _, x, _, drawn = hands.launch(j, seen)
            self.assertLess(np.linalg.norm(x - drawn), .03)

    @unittest.skipIf(torch is None, "Requires PyTorch")
    def test_play_repeats(self):
        try:
            assets.weights()
        except ValueError:
            self.skipTest("Requires `python -m phl_brains match verify`")
        from .pond import play, table
        one, two = (play("gather", "rush", "D01", seconds=2, processes=1) for _ in range(2))
        self.assertEqual(one.films, two.films)
        self.assertEqual((len(one.films), len(one.films[0]), len(one.films[0][0])), (2, 61, 43))
        self.assertEqual([r["Forward"] for r in table(one, echo=False)], ["gather", "rush"])


if __name__ == "__main__":
    unittest.main()
