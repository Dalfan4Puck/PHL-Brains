"""Slot trial for the same two-way player with and without an extra defensive decision."""

import json
import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy") from exc

from research.duel import netcover, recount


def pack(**kw):
    return np.frombuffer(json.dumps(kw).encode(), "u1")


class NearGoal(unittest.TestCase):
    def setUp(self):
        p = recount.SWITCH
        self.choice = dict(passed=True, lesson=dict(partial=False, models=["a", "b", p]))
        self.two = {
            "w": np.array([1]),
            "x": np.array([2]),
            "settings": pack(
                base=1, balance="learn", steering=dict(base=p), release=dict(parent=p), combination="two"
            ),
        }
        self.one = {
            "w": np.array([1]),
            "exit.w": np.array([3]),
            "settings": pack(base=1, exit=self.choice),
        }

    def test_one_change(self):
        w = netcover.merge(self.two, self.one)
        cfg = json.loads(w["settings"].tobytes())
        self.assertEqual(cfg.pop("exit"), self.choice)
        self.assertEqual(cfg, json.loads(self.two["settings"].tobytes()))
        for k in ("x", "w"):
            np.testing.assert_array_equal(w[k], self.two[k])
        self.assertNotIn("exit.w", self.two)
        self.assertEqual(list(w["exit.w"]), [3])

    def test_swapped_source(self):
        for err in (
            {"w": np.array([0])},
            {"exit.w": np.array([np.nan])},
            {"xtra": np.array([1])},
            {"settings": pack(base=2, exit=self.choice)},
            {"settings": pack(base=1, exit=dict(self.choice, passed=False))},
        ):
            with self.assertRaises(ValueError):
                netcover.merge(self.two, dict(self.one, **err))
        with self.assertRaises(ValueError):
            netcover.merge(self.two, {k: v for k, v in self.one.items() if k != "exit.w"})

    def test_seats(self):
        self.assertEqual(recount.SLOT["slotG"], [recount.BOTH_ENDS] * 2)
        self.assertEqual(recount.SLOT["slotH"], [recount.BOTH_ENDS, recount.COVER])
        self.assertIn(("netcover", "slotG", "slotH"), recount.PAIRS)
