"""No row may depend on its unseen opponent's true action."""

from types import SimpleNamespace
import unittest
import numpy as np

from research.duel import contestice as ice, duelnet as d


def table(n=1):
    raw = np.zeros((n, 10, len(ice.FIELDS)), "f")
    for i, (a, b) in enumerate(ice.ACTIONS):
        for seat in range(2):
            row = raw[:, i, seat * len(ice.COLS) : (seat + 1) * len(ice.COLS)]
            row[:, d.COL("clock")] = 100
            row[:, d.COL("owner")] = 1 if seat else -1
            row[:, d.COL("own")] = 0.05 * (1 + b) if seat else 0.06 * (1 + a)
            row[:, d.COL("them")] = 0.06 * (1 + a) if seat else 0.05 * (1 + b)
            row[:, d.COL("current")] = a * 10 + b if seat else 0
    return raw


class TestDuelNet(unittest.TestCase):
    def test_reversal_of_seats(self):
        y, z = d.views(table())
        self.assertEqual(y[1, 2, 1, d.COL("current")], 12)
        self.assertEqual(y[0, 2, 1, d.COL("current")], 0)
        result = d.play(y, np.array([1, 2]), np.array([2, 0]))
        self.assertEqual(result[1, d.COL("current")], 22)
        self.assertAlmostEqual(result[0, d.COL("them")], 0.05)
        self.assertEqual(z.shape, (2, len(ice.COLS)))

    def test_replies_change_credit(self):
        y, z = d.views(table())
        zero = np.array([0, 0])
        before = d.labels(y, z, zero)
        self.assertTrue((before[:, 0] == 0).all())
        y[1, 1, 2, d.COL("current")] += 10
        after = d.labels(y, z, np.array([0, 2]))
        self.assertAlmostEqual(float(after[1, 1, 5] - before[1, 1, 5]), 0.08, places=6)
        np.testing.assert_array_equal(before, d.labels(y, z, zero))
        np.testing.assert_array_equal(before[0], after[0])

    def test_repeat_and_ownership_guards(self):
        a = table(5)
        a[1, -1, d.COL("own")] += 0.11
        a[2, -1, d.COL("goal")] = 1
        a[3, 1, d.COL("owner")] = 0
        np.testing.assert_equal(
            d.stable(a, np.array([0, 0, 0, 0, 0.21])), [True, False, False, False, False]
        )
        with self.assertRaises(ValueError):
            d.views(a)

    def test_later_control_does_not_earn_protection(self):
        y, rep = d.views(table())
        a = d.details(rep)
        b = dict(a, margin=2.0, movingFree=1.0)
        self.assertFalse(d.improvement(a, b, True))
        self.assertTrue(d.improvement(a, dict(b, carry=0.06), True))
        self.assertFalse(d.improvement(a, dict(b, goalsAgainst=1), False))
        self.assertFalse(d.improvement(a, dict(b, swings=1), False))

    def test_whole_games(self):
        rng = np.random.default_rng(22)
        games = np.repeat(np.arange(1, 21), 4)
        n = len(games)
        y, rep = d.views(table(n // 2))
        q = dict(
            x=rng.normal(size=(n, 4)).astype("f"),
            keys=rng.normal(size=(n, 3, 3)).astype("f"),
            role=np.tile([2, 1], n // 2),
            games=games,
            held=games % 7 == 0,
            made=np.zeros((n, 3, 3), dtype=bool),
            matrix=y,
            repeat=rep,
        )
        args = SimpleNamespace(device="cpu", count=1, steps=1, threshold=0.03, penalty=0.5, seed=9)
        choices, _, _, _ = d.fit(q, args)
        self.assertTrue((choices["check"][1::2] == 0).all())
        self.assertTrue((choices["protect"][::2] == 0).all())
        scores = d.score(q, choices, q["held"])
        self.assertEqual(scores["check"]["ordinary"]["starts"], 8)
        self.assertIsInstance(d.qualifies(scores), list)
        choices["check"][::2] = 1
        scores = d.score(q, choices, q["held"])
        self.assertEqual(scores["check"]["ordinary"]["requested"], 4)
        self.assertEqual(scores["check"]["ordinary"]["changed"], 0)
        intervals = d.paired(q, choices, q["held"], "protect", "check", "straight", 99)
        self.assertEqual(intervals["games"], 2)
        self.assertEqual(len(intervals["carry"]), 3)
