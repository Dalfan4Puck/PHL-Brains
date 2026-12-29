"""The drill of research/pass_across asks the game for what we think it asks, and counts the answers right."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main, skipIf

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.finish.goalie import G, SLOWS, fly
    from phl_brains.ctu.geometry import NET
    from phl_brains.ctu.protocol import Frame, Protocol, angles, timing, validate
    from research.pass_across import drill, house


class Bench:
    """A house team that does nothing and remembers what it was shown."""
    def __init__(self):
        self.guards, self.openings = {9}, []
        self.skating = SimpleNamespace(assign=lambda side: None, wrists=lambda frame, k, u: {0: np.zeros((timing(k), 3))})

    def begin(self, opening):
        self.openings.append(opening)

    def step(self, frame):
        return frame.hold()


class Paper:
    """A rink that refuses what the game would refuse. The puck slides and flies, nobody moves and nobody stops it."""
    def __init__(self):
        self.total = 0

    def begin(self, f, b, spin, aim=None, focus=0):
        live = validate(b)
        self.slots, self.f, self.b, self.spin = np.where(live[:, None], b[:, :3], 0), np.zeros(12, "f"), b.copy(), spin
        self.f[4:10], self.extra = f[4:10], np.zeros((10, 12), "f")
        self.extra[:, :2] = angles(b) if aim is None else aim
        self.t, self.total = 0, self.total + 55
        return self.frame()

    def frame(self):
        f = self.f.copy()
        f[0] = f[2] = self.t
        return Frame(f, self.spin.copy(), self.b.copy(), self.extra.copy())

    def interval(self, n, u, wrists=None):
        Protocol.pack(self, n, u)
        if any(np.shape(w) != (n, 3) or not self.slots[i, 0] for i, w in (wrists or {}).items()):
            raise ValueError("Bad wrist packet")
        steps = np.zeros((n, 623), "f")
        for i in range(n):
            p, v = self.f[4:7], self.f[7:10]
            v *= 1 - .01 * (SLOWS + 8.25 * max(np.linalg.norm(v) - 28.63, 0) / max(np.linalg.norm(v), 1e-6))
            if p[1] > drill.FLOOR + .001 or v[1] > .05:
                v[1] -= .01 * G
            p += .01 * v
            if p[1] < drill.FLOOR:
                p[1], v[1] = drill.FLOOR, 0
            steps[i, 4:12] = self.f[4:12]
            men = steps[i, 19:619].reshape(10, 60)
            men[:, :48], men[:, 48:] = self.b, self.extra
        self.t, self.total = self.t + 1, self.total + n
        return self.frame(), steps


@skipIf(np is None, "Requires NumPy")
class PassAcrossTest(TestCase):
    def test_places(self):
        c = drill.cases()
        a, b = c[:, :2], c[:, 2:4]
        self.assertEqual(len(c), drill.CASES)
        self.assertTrue((a[:, 0] * b[:, 0] < 0).all())                      # every pass goes to the other side
        self.assertTrue((np.minimum(a[:, 1], b[:, 1]) >= 2.5).all())
        far = np.hypot(*b.T)
        for k, (near, end) in enumerate(drill.GROUPS):
            self.assertTrue(((far[k::3] >= near) & (far[k::3] <= end)).all())
        self.assertEqual(set(np.sign(b[:6, 0])), {-1, 1})
        for x in np.linspace(0, 1, 101):
            self.assertGreater(np.hypot(*((a + x * (b - a)) - (0, drill.STANDS)).T).min(), 2.1)

    def test_a_high_shot_arrives_high(self):
        for way in (4., 7., 11.):
            self.assertAlmostEqual(float(fly(way, drill.SHOT, drill.lift(way, .9), drill.FLOOR)[1]), .9, 2)

    def test_the_forecast_slides_the_same_puck(self):
        c = drill.cases()
        for speed in drill.SPEEDS:
            puck, arrives = house.slide(c[:, :2], c[:, 2:4], speed)
            self.assertTrue((arrives > 3).all())
            for i in (0, 17, 50):
                k, b = arrives[i], c[i, 2:4]
                self.assertEqual(puck[i, k, [0, 3, 5]].tolist(), [b[0], 0, 0])
                before = np.hypot(puck[i, k - 1, 0] - b[0], NET - puck[i, k - 1, 2] - b[1])
                self.assertLess(before, .055 * speed)
                self.assertAlmostEqual(np.hypot(*puck[i, 0, [3, 5]]), speed)

    def test_the_whole_drill_on_paper(self):
        team, ice = Bench(), Paper()
        with TemporaryDirectory() as folder:
            d = drill.play(Path(folder) / "new", [1], ice, team, said=lambda *_: None)
            again = drill.read(Path(folder) / "new" / "result.npz")
        self.assertTrue(all(np.array_equal(d[k], again[k]) for k in d))
        kinds = [drill.KINDS[int(k)] for k in d["rows"][:, 1]]
        self.assertEqual({k: kinds.count(k) for k in drill.KINDS}, {"settle": 2, "slide": 3, "hold": 3, "shot": 100, "same": 3})
        ax, aout, bx, bout = d["cases"][1, :4]
        for r, kind in enumerate(kinds):
            t = d["track"][d["ends"][r]:d["ends"][r + 1]]
            if kind == "slide":                                             # leaves A and stops within a step of B
                self.assertLess(np.hypot(t[0, 0] - ax, t[0, 2] - aout), .25)
                self.assertLess(np.hypot(t[-1, 0] - bx, t[-1, 2] - bout), .75)
            if kind == "shot":                                              # leaves B and reaches the goal line where it was aimed
                k = np.flatnonzero(t[:, 2] <= 0)[0]
                there = t[k - 1] + t[k - 1, 2] / (t[k - 1, 2] - t[k, 2]) * (t[k] - t[k - 1])
                x, height = drill.AIMS[int(d["rows"][r, 4])]
                self.assertLess(np.hypot(t[0, 0] - bx, t[0, 2] - bout), .35)
                self.assertLess(abs(there[0] - x), .02)
                self.assertLess(abs(there[1] - max(height, drill.FLOOR)), .06)
        shot = team.openings[-1]
        self.assertEqual(shot.f[-34:, 0].tolist(), list(range(-33, 1)))
        self.assertEqual(shot.roles.tolist(), [1, 0, 0, 0, 0, 0, 0, 0, 0, 3])
        s = drill.shots(d)
        self.assertFalse(s["goal"].any())                                   # nobody blows a whistle on paper
        self.assertTrue((s["late"][s["speed"] > 0] > 0).all())              # he still stands where the pass came from
        self.assertTrue((s["late"][s["speed"] == 0] == 0).all())

    def test_counting(self):
        case, k = np.repeat(np.arange(3), 100), np.tile(np.arange(100), 3)
        arms = [(0, 0), *((int(v), w) for v in drill.SPEEDS for w in drill.WAITS)]
        s = dict(case=case, speed=np.array([arms[i // 10][0] for i in k]), wait=np.array([arms[i // 10][1] for i in k]), aim=k % 10, goal=(k >= 10) & (k % 10 == 4),
                 says=np.where(k % 10 == 4, .9, .1), late=(k >= 10) * 1., metres=np.repeat([4., 6., 8.], 100))
        rows = drill.table(s, "goal")
        self.assertTrue(np.allclose([r["all_ten"] for r in rows], [[0.] * 3] + [[.1] * 3] * 9))
        self.assertEqual([r["best_one"][0] for r in rows], [0.] + [1.] * 9)
        self.assertEqual([r["late"] for r in rows], [0.] + [1.] * 9)


if __name__ == "__main__":
    main()
