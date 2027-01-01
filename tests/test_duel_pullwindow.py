import unittest
from unittest.mock import patch

import numpy as np

from research.duel import pullwindow as w


def event(tick, phase="past", clean=False, full=True):
    return dict(tick=tick, full=full, clean=clean, firstBreak="simultaneous", phase=phase)


class PullWindowTest(unittest.TestCase):
    def test_eligibility_boundaries_and_denominator(self):
        moments = np.array([13, 14, 29, 30, 47, 48, 53, 54])
        seen, missed, matches, far = w.count(moments, {3: event(50)})
        self.assertEqual(dict(seen), dict(all=1, full=1, clash=1, past=1))
        self.assertFalse(missed)
        self.assertEqual(matches, [dict(event=3, eligible=True, first=30, last=47)])
        self.assertEqual(far, 2)
        with self.assertRaises(ValueError):
            w.count(moments[::-1], {})

    def test_same_read_can_cover_several_plays(self):
        seen, missed, rows, far = w.count(
            np.array([21, 35, 85]),
            {0: event(38, "next"), 1: event(40, clean=True), 2: event(58, full=False), 3: event(59)},
        )
        self.assertEqual(dict(seen), dict(all=2, full=2, win=1, clash=1, next=1))
        self.assertEqual(dict(missed), dict(all=2, full=1, clash=1, past=1))
        self.assertIsNone(rows[3]["last"])
        self.assertEqual(far, 1)

    def test_only_perceived_threats_after_history(self):
        o = np.zeros((9, 160), "f")
        r = np.tile([0.05, 0.1, 0.85], (len(o), 1))
        o[4, 9] = 1
        r[5] = [0.05, 0.8, 0.15]
        o[6, 24] = 1.3
        t = np.ones((len(o), 3, 2), "f")
        b = np.full((len(o), 3), 0.6, "f")
        b[7] = 0
        with patch.object(w.tipcast, "predict", return_value=(t, b)):
            np.testing.assert_array_equal(w.opportunities(None, o, r), w.replyclock.clock(9)[[3, 8]])
        r[3] = [1.1, -0.1, 0]
        with self.assertRaises(ValueError):
            w.opportunities(None, o, r)
        with self.assertRaises(ValueError):
            w.opportunities(None, o, r[:, 0])
