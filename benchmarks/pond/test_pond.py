"""python -m unittest benchmarks.pond.test_pond"""
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None
else:
    from phl_brains.ctu import assets, openings
    from . import bodies, fit, hands, ice, pond

try:
    import torch
except ImportError:
    torch = None


def alone(x, v, steps, **more):
    """Pucks without skaters."""
    puck, n = ice.Puck(x, v), len(x)
    nothing = np.zeros((n, 1, steps, ice.DIM)), np.zeros((n, 1, 9)), np.zeros((n, 1, 8, 3)), np.zeros((n, 1))
    return puck.step(*nothing, **more)


def player(z=0., keeper=0, x=0., **more):
    """One who stands at x, z and looks along +z."""
    b = np.zeros(48)
    b[0] = b[1] = b[10] = b[17] = b[28] = 1
    b[2], b[4:7], b[24] = keeper, (x, .034, z), z + 1
    man = bodies.Body(b, (30, 0))
    for k, v in more.items():
        setattr(man, k, v)
    return man


def skate(man, keys, seconds):
    for t in range(round(30 * seconds)):
        man.move(np.r_[keys, np.zeros(12 - len(keys))], (0, 30, 0), pond.timing(t))
    return man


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
        pose, past = man.pose[None, None].copy(), man.past[None, None].copy()
        out = puck.step(man.plan(ice.load()["SPRING"])[None, None, :1], pose, past, np.ones((1, 1)))
        self.assertGreater(out["impulse"].sum(), .15)
        np.testing.assert_allclose(puck.v[0, [0, 2]], [-1.693, 9.476], atol=.4)
        self.assertAlmostEqual(np.linalg.norm(out["blades"][0, 0, 0, [9, 11]]), 11.11, delta=.4)

    def test_skating(self):
        """The numbers of the tapes: 2 m/s2 ahead and backwards, no faster than 7.5 m/s without a sprint, the same to both sides."""
        man = skate(player(), (0, 1), 1)
        self.assertAlmostEqual(man.vz, 1.98, delta=.02)
        self.assertAlmostEqual(man.z, 1.0, delta=.03)
        for drive in (1, -1):
            self.assertAlmostEqual(skate(player(z=-20 * drive), (0, drive), 6).vz, 7.5 * drive, delta=.05)
        right, left = (skate(player(vz=5.), (side, 1, 0, slide), 1) for side, slide in ((1, 1), (-1, 1)))
        np.testing.assert_allclose((right.x, right.z, right.vx, right.yaw), (-left.x, left.z, -left.vx, -left.yaw), atol=1e-9)

    def test_goalie(self):
        """He cannot leave through his net, nobody skates through him, and a puck bounces off him."""
        back = skate(player(z=38.5, keeper=1), (0, 1, 1), 3)
        self.assertLessEqual(back.z, bodies.CAGE[1])
        man, goalie = player(z=36, vz=5.), player(z=38, keeper=1)
        for t in range(30):
            skate(man, (0, 1), 1 / 30)
            bodies.apart(man, goalie)
        self.assertGreater(goalie.z - man.z, .8)
        goalie = player(z=39, keeper=1)
        boxes = pond.keepers([SimpleNamespace(men={9: goalie})])
        for guard, goal in ((boxes, 0), (None, 1)):
            puck = ice.Puck([[0, .076, 36]], [[0, 0, 25.]])
            out = puck.step(np.zeros((1, 1, 20, ice.DIM)), np.zeros((1, 1, 9)), np.zeros((1, 1, 8, 3)), np.zeros((1, 1)), boxes=guard)
            self.assertEqual(out["goal"][0], goal)

    def test_resting_puck(self):
        """A blade that sweeps faster and faster takes a puck along: it touches it all the time and lets it neither through nor bounce off."""
        p = dict(ice.load(), NOISE=[0, 0])
        for way in (1, -1):
            man, puck = player(), ice.Puck([[0, .076, -20]], [[0, 0, 0.]], params=p)
            pose, past, touch = man.pose[None, None].copy(), man.past[None, None].copy(), []
            for t in range(60):
                if t == 30:
                    puck.x[0] = man.tip + [.17 * way, .05, 0]
                man.move(np.zeros(12), (0, 40, way * .06 * max(0, t - 30) ** 2), 3)
                out = puck.step(man.plan(np.array(p["SPRING"]))[None, None], pose, past, np.ones((1, 1)), rink=False)
                man.settle(out["blades"][0, 0], past[0, 0].copy())
                touch += [k > ice.FEEL for k in out["impulse"][0, :, 0]]
            self.assertGreater(np.mean(touch[110:]), .9)
            self.assertLess(np.linalg.norm(puck.x[0] - man.tip), .5)
            self.assertGreater(way * puck.x[0, 0], .8)

    def test_overlap(self):
        """A roll of the wrist can turn the blade into the puck. The game moves the puck out of the way and does not shoot it."""
        for way in (1, -1):
            man = player()
            man.move(np.zeros(12), (0, 40, 0), 3)
            puck = ice.Puck([man.tip + [.12 * way, .05, 0]], [[-.3 * way, 0, 0]], params=dict(ice.load(), NOISE=[0, 0]))
            x = puck.x[0, 0]
            puck.step(man.plan(np.array(puck.p["SPRING"]))[None, None, :1], man.pose[None, None].copy(), man.past[None, None].copy(), np.ones((1, 1)), rink=False)
            self.assertGreater(way * (puck.x[0, 0] - x - .01 * puck.v[0, 0]), .005)
            self.assertLess(abs(puck.v[0, 0]), 1)

    def test_counting(self):
        """Row and play keep the two forwards apart. The published run of Gather against Rush is the measure."""
        run = pond.published("gather-1v1")
        a, b = pond.row(run), pond.row(run, 1)
        self.assertEqual((a["Control s/min"], b["Control s/min"]), (10.05, 4.04))
        seen = []
        with mock.patch.object(pond, "run", lambda jobs, *_: [seen.append(j) or dict(film=[]) for j in jobs]):
            got = pond.play("gather", "rush", "D01", seeds=[4, 7], processes=1)
        one, two = pond.source("gather"), pond.source("rush")
        self.assertEqual(seen, [("D01", one, two, 4), ("D01", two, one, 4), ("D01", one, two, 7), ("D01", two, one, 7)])
        self.assertEqual([r["side"] for r in got.shifts], [0, 1, 0, 1])

    def test_measured_contacts(self):
        got = fit.score(fit.table("contact", 0), ice.load(), echo=False)
        self.assertGreater(got["right"], .83)
        self.assertGreater(got[33]["same"], .95)            # after a third of a second it agrees with the game on kept or lost
        self.assertLess(abs(got[33]["real"] - got[33]["pond"]), .03)

    def test_busy_hands(self):
        """The recorded solo drill: our rules give its own counts, the rebuilt launch meets its first step, and the pond with
        the same wrists carries and pulls the puck across. The game holds it for 1.42 s and pulls it back 119 times."""
        seen, wrist = hands.recording()
        crossed = hands.sides(seen)
        self.assertEqual(((crossed >= 1).sum(), (crossed >= 2).sum(), len(wrist)), (127, 119, 128))
        for j in range(8):
            _, x, _, drawn = hands.launch(j, seen)
            self.assertLess(np.linalg.norm(x - drawn), .03)
        got = hands.play(seen, lambda k, i, man, puck: wrist[i, k])
        crossed, off = hands.sides(got), ice.size(got["puck"] - seen["puck"])
        self.assertLess(np.median(off[:, 29]), .1)
        self.assertGreater(got["held"].sum(1).mean() / 100, 1.)
        self.assertGreater((crossed >= 1).sum(), 120)
        self.assertGreater((crossed >= 2).sum(), 60)

    @unittest.skipIf(torch is None, "Requires PyTorch")
    def test_play_repeats(self):
        """The same seed gives the same shift, another seed another one, and the blades' blows reach the score."""
        try:
            assets.weights()
        except ValueError:
            self.skipTest("Requires `python -m phl_brains match verify`")
        one, two = (pond.play("gather", "rush", "D01", seconds=2, processes=1, seeds=[0, seed]) for seed in (0, 1))
        self.assertEqual(one.films[:2], one.films[2:])
        self.assertEqual(one.films[:2], two.films[:2])
        self.assertNotEqual(two.films[:2], two.films[2:])
        self.assertEqual((len(one.films), len(one.films[0]), len(one.films[0][0])), (4, 61, 43))
        self.assertEqual([r["Forward"] for r in pond.table(one, echo=False)], ["gather", "rush"])
        self.assertGreater(sum(m["contacts"] for r in one.shifts for m in r["metrics"]), 0)


if __name__ == "__main__":
    unittest.main()
