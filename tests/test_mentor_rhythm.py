"""A sweep must bring the puck back, on both axes, with control after the return."""

import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Hockey measurements need NumPy") from exc

from research.mentor.rhythm import matched, reversal


class ReturnStroke(unittest.TestCase):
    def setUp(self):
        x = np.interp(np.arange(30), [0, 8, 16, 29], [0, 0.61, 0, 0])
        self.swing = np.column_stack([x, x])

    def test_two_strokes(self):
        a = reversal(self.swing, self.swing)
        b = reversal(-self.swing, -self.swing)
        self.assertEqual(a, b)
        self.assertEqual(a[0], 0)
        self.assertLessEqual(a[2], 20)
        self.assertIsNotNone(reversal(self.swing, self.swing * 0.44))
        self.assertIsNone(reversal(self.swing, self.swing * 0.44, 0.58, 0.58))

    def test_puck_must_follow_the_blade(self):
        self.assertIsNone(reversal(self.swing, -self.swing))
        self.assertIsNone(reversal(self.swing, np.zeros_like(self.swing)))
        self.assertIsNone(reversal(self.swing, np.maximum.accumulate(self.swing, axis=0)))
        self.assertIsNone(reversal(self.swing, self.swing * [1, 0]))

    def test_must_hold_another_nine_frames(self):
        late = np.zeros_like(self.swing)
        late[15:] = self.swing[:15]
        self.assertIsNone(reversal(late, late))

    def test_matching_weights_the_player_distribution(self):
        def row(k, v):
            return dict(bucket=k, turn=v, wide=v, speed=7, bladeSpeed=6, bladeRange=0.5, puckRange=0.4)

        people = [row("a", None), row("a", [1, 5, 10]), row("b", None)]
        report = matched(people, [row("a", None), row("b", [1, 5, 11]), row("z", None)])
        self.assertEqual(report["turn"], [0.25, 0.5])
        self.assertEqual(report["matched"], 2)
        self.assertEqual(report["leastBin"], 1)
