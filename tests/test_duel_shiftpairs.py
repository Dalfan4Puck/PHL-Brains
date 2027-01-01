"""The clips must keep the player, side and legal lead-in intact."""

import unittest

try:
    import numpy  # noqa: F401
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import shiftpairs as pairs


class Replays(unittest.TestCase):
    def comparison(self):
        def side(ct, goal=0):
            return {
                "meta": {"carrier": 5},
                "carrier": {"control": 100 - ct, "gf": 0},
                "defender": {"control": ct, "gf": goal},
            }

        books = [
            {k: side(50) for k in "abcdef"},
            {k: side(n) for k, n in zip("abcdef", (71, 49, 60, 0, 100, 1))},
        ]
        flags = {k: dict(acted=k != "d", same=k == "b", early=k == "e", tick=153) for k in "abcdef"}
        event = dict(
            role="defender", tick=282, breakout=True, sustained=True, held=True, beaten=True, clear=False
        )
        hits = [[dict(event, key="c", tick=152), dict(event, key="f")], [dict(event, key="a")]]
        return books, hits, flags

    def test_cut(self):
        clips = pairs.moments(*self.comparison(), "defender")
        self.assertEqual([c[0] for c in clips], ["a", "f", "c"])
        self.assertEqual(clips[0][1], 1.57)
        self.assertIn("right", clips[0][2])
        self.assertIn("left", clips[1][2])
        self.assertIn("Red", clips[0][3])
        self.assertEqual(clips[2][1], 0.28)
        self.assertTrue(all("Blue" in v[3] for v in pairs.moments(*self.comparison(), "carrier")))

    def test_no_honest_change(self):
        books, hits, flags = self.comparison()
        for row in flags.values():
            row["early"] = True
        with self.assertRaises(ValueError):
            pairs.moments(books, hits, flags, "defender")
