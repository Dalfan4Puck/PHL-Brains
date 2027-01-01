import unittest

import numpy as np

from research.duel import deflect, glide, glidefit, returnstroke as s, trajectory
from research.mentor import student


class Return(unittest.TestCase):
    def fixture(self):
        world = np.zeros((1, 92), "f")
        world[:, 2] = 6
        world[:, 10] = 1
        world[:, 31] = 16
        world[:, 34] = -65
        world[:, 86] = 4
        orders = np.zeros((1, 12, 2, 8), "f")
        orders[0, :, 0, 7] = -17.0
        return dict(
            raw=world,
            prior=np.zeros((1, 3), "f"),
            previous=np.zeros((1, 3), "f"),
            keys=orders,
            seat=np.array([0]),
            chosen=np.array([5]),
        )

    def test_momentum_and_limits(self):
        q = self.fixture()
        ordinary, fast, braked = s.orders(q, 0)
        np.testing.assert_array_equal(ordinary, q["keys"][0, :, 0, 5:])
        np.testing.assert_array_equal(braked[:3], fast[:3])
        earlier = np.vstack([q["previous"], q["prior"], braked])
        deltas = np.diff(earlier, axis=0)
        self.assertTrue((abs(deltas) <= student.LIMIT + 1e-5).all())
        self.assertLess(abs(deltas[4, 2]), 3)
        self.assertGreater(abs(fast[3, 2] - fast[2, 2]), 10)
        self.assertTrue((braked <= student.HI).all())
        self.assertTrue((braked >= student.LO).all())

    def test_exact_handoff(self):
        q = self.fixture()
        expected = s.orders(q, 0)[2]
        o = q["raw"]
        calls = []

        def pick(o, last, old, ask):
            calls.append(1)
            table = deflect.menu(old, o[:, 10], ask[:, 5:8])
            return 5, 0.5, table[0, 5]

        tool = s.Blend(("open",), pick)
        b = np.array([[0.0, 0.95, 0.05]], "f")
        req = np.zeros((1, 8), "f")
        prior = req.copy()
        for _ in range(3):
            actual = tool.act(o, o, o, b, prior, req)
            np.testing.assert_array_equal(actual, req)
        for i, next_hand in enumerate(expected):
            req = q["keys"][0, i, :1].copy()
            req[0, 0] = i % 2
            old = req.copy()
            actual = tool.act(o, o, o, b, prior, req)
            np.testing.assert_array_equal(req, old)
            np.testing.assert_array_equal(actual[0, :5], req[0, :5])
            np.testing.assert_allclose(actual[0, 5:8], next_hand, atol=1e-5)
            prior = actual
        self.assertEqual(len(calls), 1)
        self.assertEqual(tool.recovery, 0)
        tool.reset()
        self.assertEqual(tool.count, 0)

    def test_no_leak_between_turns(self):
        q = self.fixture()
        ref = s.orders(q, 0)[2].copy()
        q["keys"][0, 6:, 0, 7] = -32
        new = s.orders(q, 0)[2]
        np.testing.assert_array_equal(new[:6], ref[:6])
        self.assertFalse(np.array_equal(new[6:], ref[6:]))

    def test_no_stolen_reaction(self):
        q = self.fixture()
        o = q["raw"]
        tool = s.Blend(("open",), lambda *args: self.fail("overrode defense"))
        order = np.zeros((1, 8), "f")
        for _ in range(11):
            np.testing.assert_array_equal(tool.act(o, o, o, np.array([[0, 0, 1]]), order, order), order)

    def test_never_select_impossible(self):
        expected = 12 + len(trajectory.EVENTS) + len(glidefit.MORE)
        z = np.zeros((3, 2, deflect.N, expected), "f")
        use = np.ones(z.shape[1:3], bool)
        i = 12 + len(trajectory.EVENTS) + glide.EXTRA.index("margin")
        z[:, :, 3, i] = 0.8
        z[:, 0, 1, i] = 0.5
        use[:, 3] = False
        pick, _ = glidefit.rank(z, use, 0.1, 0.67)
        np.testing.assert_array_equal(pick, [1, 0])
        z[:, 1, 5, i] = 0.17
        z[:, 1, 5, 12 + len(trajectory.EVENTS) + glide.EXTRA.index("race")] = 1
        np.testing.assert_array_equal(glidefit.rank(z, use, 0.1, 0.67)[0], [1, 0])

    def test_no_trade_of_wins_for_jerks(self):
        orig = dict(
            n=13,
            snaps=3,
            lastMargin=8,
            lastMoving=7,
            away=7,
            race=3,
            margin=0.1,
            moving=0.1,
            danger=0.1,
            gf=0,
            ga=0,
        )
        new = dict(orig, snaps=1, lastMargin=11, lastMoving=8, margin=0.2, moving=0.3)
        study = dict(original=orig, repeat=orig.copy(), fast=orig, braked=new)
        self.assertTrue(s.better(study, "open"))
        self.assertTrue(s.better(study, "contested"))
        new["snaps"] = 4
        self.assertFalse(s.better(study, "contested"))
        new["snaps"] = 1
        study["repeat"]["lastMargin"] = 12
        self.assertFalse(s.better(study, "open"))
        study["repeat"]["margin"] = 0.4
        self.assertFalse(s.better(study, "contested"))

    def test_continuous_stick_motion(self):
        rng = np.random.default_rng(89)
        for _ in range(90):
            a = rng.uniform(student.LO, student.HI).astype("f")
            b = np.clip(a + rng.uniform(-student.LIMIT, student.LIMIT), student.LO, student.HI).astype(
                "f"
            )
            c = rng.uniform(student.LO, student.HI).astype("f")
            a[0], b[0], c[0] = np.rint([a[0], b[0], c[0]])
            result = s.ease(a, b, c)
            self.assertTrue(((result >= student.LO) & (result <= student.HI)).all())
            u = b - a
            v = result - b
            self.assertTrue((abs(v) <= student.LIMIT + 1.0e-4).all())
            self.assertFalse(((u * v < 0) & (np.minimum(abs(u), abs(v)) > 3)).any())
