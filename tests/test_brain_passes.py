"""Passes are found, marked and counted alike for people, the game and the rink. Small made-up plays, seen from both sides."""
from unittest import TestCase, main, skipIf

try:
    import numpy as np
except ImportError:
    np = None
else:
    from research.brain import passes


def play(rival=None, target=(4., 15.), T=75, leaves=20, speed=15., mate=(4., 15.), start=(-4., 5.)):
    """Red 0 skates up the ice with the puck and sends it toward target after `leaves` samples. Red 1 waits at mate. rival: where blue 5 stands."""
    body, roles = np.zeros((T, 10, 13)), np.array([1, 1, 0, 0, 3, 1, 0, 0, 0, 3])
    t = np.arange(T)[:, None] / 30
    places = {0: (start, (0., 3.)), 1: (mate, (0., 0.)), 4: ((0., -39.), (0., 0.)), 5: (rival or (12., -20.), (0., 0.)), 9: ((0., 39.), (0., 0.))}
    for i, (at, pace) in places.items():
        body[:, i, :2], body[:, i, 2:4] = np.array(at) + t * pace, pace
        body[:, i, 5] = 1 if i < 5 else -1
        body[:, i, 7:10] = np.stack([body[:, i, 0], np.full(T, .05), body[:, i, 1]], 1)
        body[:, i, [10, 12]] = pace
    puck = np.zeros((T, 6))
    puck[:, 1] = .08
    puck[:leaves, [0, 2]], puck[:leaves, 5] = body[:leaves, 0][:, [7, 9]], 3
    p = puck[leaves - 1, [0, 2]].copy()
    v = (np.array(target) - p) / np.linalg.norm(np.array(target) - p) * speed
    taken = None
    for k in range(leaves, T):
        p, v = p + v / 30, v * (1 - passes.SLOWS / 30)
        for i in (1, 5):
            if taken is None and np.linalg.norm(body[k, i][[7, 9]] - p) < .4:
                taken = i
        if taken is not None:
            p, v = body[k, taken][[7, 9]].copy(), np.zeros(2)
        puck[k, [0, 2]], puck[k, [3, 5]] = p, v
    return puck, body, roles


def swapped(puck, body, roles):
    """The same play with the sides changed: the rink turned by half a turn, red is blue."""
    p, b = puck * [-1, 1, -1, -1, 1, -1], body[:, [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]] * [-1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1, 1, -1]
    return p, b, roles[[5, 6, 7, 8, 9, 0, 1, 2, 3, 4]]


@skipIf(np is None, "Requires NumPy")
class PassesTest(TestCase):
    def test_a_pass_that_arrives(self):
        for turn, first in ((lambda *a: a, 0), (swapped, 5)):
            g = passes.Clip(*turn(*play()))
            r = passes.find(g)
            self.assertEqual(len(r["sample"]), 1)
            self.assertEqual((r["giver"][0], r["mate"][0], r["next"][0]), (first, first + 1, first + 1))
            self.assertTrue(r["arrived"][0] and r["ours"][0] and r["kept"][0])
            self.assertLess(abs(r["sample"][0] - 19), 3)
            self.assertLess(abs(r["speed"][0] - 15), 1.5)
            self.assertLess(r["miss"][0], .5)
            m = passes.marks(g)
            self.assertEqual(m[r["sample"][0], first], passes.GIVES)
            self.assertEqual(m[r["caught"][0], first + 1], passes.GETS_FREE)
            self.assertFalse(m[:, 5 - first:9 - first].any())

    def test_a_rival_in_the_way(self):
        clean, r = (passes.find(passes.Clip(*play(rival=w))) for w in (None, (.1, 11.)))
        self.assertEqual((r["giver"][0], r["mate"][0], r["next"][0]), (0, 1, 5))
        self.assertFalse(r["arrived"][0] or r["ours"][0])
        self.assertLess(r["lane"][0], .5)
        self.assertGreater(clean["lane"][0], 5)
        m = passes.marks(passes.Clip(*play(rival=(.1, 11.))))
        self.assertEqual(m[r["sample"][0], 0], passes.LOSES)

    def test_no_pass(self):
        self.assertFalse(len(passes.find(passes.Clip(*play(target=(-13., 9.))))["sample"]))                       # nobody there
        shot = play(target=(0., 40.26), speed=30., mate=(-2.2, 27.), start=(-4., 15.))
        self.assertFalse(len(passes.find(passes.Clip(*shot))["sample"]))                                          # at the net, close past a mate
        puck, body, roles = play()
        puck[:, [0, 2]], puck[:, [3, 5]] = body[:, 0][:, [7, 9]], [0, 3]
        g = passes.Clip(puck, body, roles)
        self.assertFalse(len(passes.find(g)["sample"]))
        self.assertTrue((g.owner == 0).all())

    def test_both_sides_are_the_same(self):
        a, b = (passes.Clip(*x) for x in (play(rival=(.1, 11.)), swapped(*play(rival=(.1, 11.)))))
        for x, y in zip(passes.mates(a), passes.mates(b)):
            np.testing.assert_allclose(x[:, :5], y[:, 5:], atol=1e-9)
        np.testing.assert_array_equal(passes.marks(a)[:, :5], passes.marks(b)[:, 5:])
        self.assertEqual(passes.exam(a)[0], passes.exam(b)[1])

    def test_table(self):
        rows = [passes.find(passes.Clip(*play(rival=w))) for w in (None, (.1, 11.), None, None)]
        t = passes.table(rows)
        self.assertEqual((t["all"]["passes"], t["all"]["arrive"], t["all"]["rival_has_it"]), (4, .75, .25))
        self.assertEqual(t["lane 0 to 0.5"]["arrive"], 0)
        self.assertEqual(sum(t[k]["passes"] for k in t if k.startswith("speed")), 4)

    def test_a_rink_is_held_against_the_game(self):
        film = play()
        r = passes.find(passes.Clip(*film))
        T = len(film[0]) - 1
        case = dict(puck=film[0], body=film[1], flag=np.zeros((T + 1, 10, 7)), roles=film[2], hand=np.ones(10), puck3=film[0][0], body3=film[1][0], flag3=np.zeros((10, 7)),
                    commands=np.zeros((T, 10, 12)), jump=np.ones((T, 10), bool), long=T, release=r["sample"][0], **{k: v[0] for k, v in r.items()})
        cases = {k: np.array([v, v]) for k, v in case.items()}

        class Tape:
            """A rink that knows the film by heart. off: metres that its puck is wrong from the moment of the pass on."""
            def __init__(self, off):
                self.film = film[0].copy(), film[1]
                self.film[0][case["release"] + 1:, 0] += off

            def reset(self, rows, starts):
                assert sorted(starts) == sorted("puck body flag hand roles puck3 body3 flag3".split()) and starts["puck"].shape == (2, 6)
                self.t = 0
                self.puck, self.body = (np.stack([x[0]] * 2) for x in self.film)

            def step(self, controls, goalies, jump):
                assert controls.shape == (2, 2, 4, 8) and goalies.shape == (2, 2, 12) and jump.shape == (2, 10)
                self.t += 1
                self.puck, self.body = (np.stack([x[self.t]] * 2) for x in self.film)

        same, wrong = passes.grade(Tape(0), cases), passes.grade(Tape(3), cases)
        self.assertEqual((same["passes"], same["arrive_in_the_game"], same["arrive_in_the_rink"], same["same_answer"], same["speed_of_the_games"]), (2, 1, 1, 1, [1, 1, 1]))
        self.assertEqual((wrong["arrive_in_the_rink"], wrong["arrive_in_both"]), (0, 0))
        self.assertAlmostEqual(wrong["after 0.3 s"]["puck_off"], 3)

    def test_what_makes_a_mate_open(self):
        far, near = (passes.Clip(*play(rival=w)) for w in ((12., -20.), (4., 13.8)))
        self.assertGreater(passes.mates(far)[0][10, 1], passes.mates(near)[0][10, 1] + .1)
        arrive, gain = passes.mates(far)
        self.assertTrue((arrive[:20, [0, 2, 3, 4, 5, 9]] == 0).all() and (gain[:20, [0, 2, 3, 4, 5, 9]] == -1).all())
        self.assertTrue((arrive[25:35] == 0).all())                                                               # the puck is on its way


if __name__ == "__main__":
    main()
