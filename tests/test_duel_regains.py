"""Report the first return even when it falls outside the one-second window."""

import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc

from research.duel import regains, sequence


class Regains(unittest.TestCase):
    def test_two_returns(self):
        a = np.full(250, -1)
        a[4:94] = a[113:123] = a[135:144] = 0
        a[97:98] = a[106:113] = a[125:135] = a[175:178] = 5
        r = regains.trace(a, 94, 5)
        self.assertEqual((r["firstReturnTick"], r["firstReclaimTick"]), (113, 125))
        self.assertEqual((r["beforeReturn"], r["afterReturn"]), (8, 13))
        self.assertEqual(r["checkerTicks"] + r["rivalTicks"] + r["looseTicks"], 100)
        stored = regains.note(a, 103, 94, 5)
        np.testing.assert_array_equal(stored[:5], [103, 250, 94, 5, 113])
        np.testing.assert_array_equal(stored[5:255], a)
        self.assertTrue((stored[255:] == -2).all())

    def test_truncation_and_returns_after_one_second(self):
        a = np.full(200, -1)
        a[23:78] = 0
        a[120:124] = 5
        a[195:] = 0
        r = regains.trace(a, 20, 0)
        self.assertEqual(r["firstReturnTick"], 120)
        self.assertEqual(r["firstReclaimTick"], 195)
        self.assertEqual(r["beforeReturn"], 55)
        self.assertEqual(r["afterReturn"], 0)
        self.assertEqual(r["rivalTicks"], 0)
        self.assertEqual(r["checkerRest"], 60)
        late = regains.trace(a, 194, 0)
        self.assertEqual(late["firstReturnTick"], -1)
        self.assertEqual(late["windowTicks"], 6)
        self.assertEqual(late["checkerTicks"], 5)

    def test_no_double_control(self):
        record = {
            "ticks": 12,
            "carrier": {"control": 4},
            "defender": {"control": 3},
            "events": {"carrier": {"control": [[2, 6]]}, "defender": {"control": [[6, 9]]}},
        }
        self.assertEqual(regains.clocks(record)[6], 5)
        record["events"]["defender"]["control"][0] = [5, 8]
        with self.assertRaises(ValueError):
            regains.clocks(record)

    def test_a_tick_is_only_counted_once_after_three_hits(self):
        o = np.full(550, -1)
        o[448:471] = o[496:524] = 0
        o[526] = 5
        rows = list(sequence.intervals(o, [427, 471, 524], 5))
        self.assertEqual([r["checkerTicks"] for r in rows], [1, 1, 1])
        self.assertEqual([r["uniqueChecker"] for r in rows], [0, 0, 1])
        self.assertEqual([r["gainAfterNextCheck"] for r in rows], [1, 1, 0])
        self.assertEqual([r["firstGainAfterReturn"] for r in rows], [1, 1, 0])
        for r in rows:
            self.assertEqual(r["uniqueBefore"] + r["uniqueAfter"], r["uniqueChecker"])
            self.assertEqual(
                r["uniqueChecker"] + r["uniqueRival"] + r["uniqueLoose"],
                r["creditEnd"] - r["checkTick"],
            )
        with self.assertRaises(ValueError):
            list(sequence.intervals(o, [427, 427], 5))

    def test_common_window_ends_before_either_next_check(self):
        def make(hit):
            return dict(
                ticks=160,
                carrier={"control": 0},
                defender={"control": 50},
                events={
                    "carrier": {"control": []},
                    "defender": {"control": [[45, 95]], "hits": [{"tick": 12}, {"tick": hit}]},
                },
            )

        end, scores = sequence.common(make(120), make(61), 12, "defender")
        self.assertEqual((end, scores), (61, [16, 16]))
        with self.assertRaises(ValueError):
            sequence.common(make(120), make(61), 61, "defender")
