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
    from examples.finish.goalie import fly
    from phl_brains.ctu.geometry import NET, blade, body_axes
    from phl_brains.ctu.protocol import timing, validate
    from research.pass_across import drill, mate
    from research.pass_across.paper import Paper


class Bench:
    """A house team that does nothing and remembers what it was shown."""
    def __init__(self):
        self.guards, self.openings, self.benches = {9}, [], [SimpleNamespace(logs=[(0, 1, 3, 0, 0, *[0.] * 16, .1, .1, .1, .5, .2)])]
        self.skating = SimpleNamespace(assign=lambda side: None, wrists=lambda frame, k, u: {0: np.zeros((timing(k), 3))}, benches=self.benches)

    def begin(self, opening):
        self.openings.append(opening)

    def step(self, frame):
        return frame.hold()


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
        self.assertTrue(np.allclose(s["late"], 0, atol=.02) == (abs(drill.usual(ax, aout) - drill.usual(bx, bout)) < .02))
        self.assertTrue((s["late"][s["speed"] > 0] > 0).all())              # he still stands where the pass came from
        self.assertTrue((s["late"][s["speed"] == 0] == 0).all())

    def test_counting(self):
        n = 3 * 100
        case, k = np.repeat(np.arange(3), 100), np.tile(np.arange(100), 3)
        arms = [(0, 0), *((int(v), w) for v in drill.SPEEDS for w in drill.WAITS)]
        s = dict(case=case, speed=np.array([arms[i // 10][0] for i in k]), wait=np.array([arms[i // 10][1] for i in k]), aim=k % 10, goal=(k >= 10) & (k % 10 == 4),
                 says=np.where(k % 10 == 4, .9, .1), late=(k >= 10) * 1., metres=np.repeat([4., 6., 8.], 100))
        rows = drill.table(s, "goal")
        self.assertEqual(len(s["goal"]), n)
        self.assertTrue(np.allclose([r["all_ten"] for r in rows], [[0.] * 3] + [[.1] * 3] * 9))
        self.assertEqual([r["best_one"][0] for r in rows], [0.] + [1.] * 9)
        self.assertEqual([r["late"] for r in rows], [0.] + [1.] * 9)

    def test_two_skaters_stand_where_the_puck_goes(self):
        for k, case in enumerate(drill.cases()[:8]):
            he = drill.begin(drill.POSES[int(case[4])], case[:2]).b[:, 9]
            men = mate.scene(case, k, he)
            live = validate(men[-1])
            self.assertEqual(np.flatnonzero(live).tolist(), [0, 1, 4, 5, 9])
            for slot, at in ((0, case[:2]), (1, case[2:4])):
                tip = blade(men[-1, [slot]])[0][0]
                self.assertLess(np.hypot(tip[0] - at[0], NET - tip[2] - at[1]), .02)
                self.assertLess(tip[1], .3)
                way = np.array([0, NET]) - men[-1, slot, [4, 6]]
                self.assertGreater(body_axes(men[-1, [slot]])[1][0] @ way / np.hypot(*way), .3)

    def test_the_mate_drill_on_paper(self):
        team, ice = Bench(), Paper()
        with TemporaryDirectory() as folder:
            d = mate.play(Path(folder) / "new", [0], ice, team, said=lambda *_: None)
        rows = mate.outcomes(d)
        self.assertEqual([mate.ARMS[r["arm"]] for r in rows], list(mate.ARMS))
        self.assertEqual([r["passes"] for r in rows], [1] * 5)
        self.assertFalse(any(r["goal"] or r["gave"] for r in rows))
        self.assertTrue(all(np.isnan(r["got"]) for r in rows))
        start = [d["track"][a, [0, 2]] for a in d["ends"][:-1]]
        self.assertTrue(np.allclose(start[0], d["cases"][0, 2:4], atol=.01))
        self.assertTrue(np.allclose(start[4], d["cases"][0, :2], atol=.01))
        self.assertEqual(mate.table(rows)["pass 12"]["scenes"], 1)


if __name__ == "__main__":
    main()
