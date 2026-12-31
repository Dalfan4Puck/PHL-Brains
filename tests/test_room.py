import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc

from research.duel import room


class RelativeMovement(unittest.TestCase):
    def test_the_player_moved_but_hands_did_not(self):
        body, hand = room.change(
            np.array([1.0, 0]),
            np.array([3.0, 1.0]),
            np.zeros(2),
            np.array([3.0, 0]),
            np.eye(2),
            np.array([[0.0, 1.0], [-1.0, 0.0]]),
            np.array([1.0, 0.0]),
        )
        self.assertAlmostEqual(body, 2.0)
        self.assertAlmostEqual(hand, 0.0)

    def test_identical_motion_with_the_other_stick_hand(self):
        v = np.array([1.0, 0.0])
        for mirror in (-1.0, 1.0):
            axes = np.diag([mirror, 1.0])
            body, hand = room.change(v, v * 1.32, np.zeros(2), np.zeros(2), axes, axes, v)
            self.assertAlmostEqual(body, 0.0)
            self.assertAlmostEqual(hand, 0.32)

    def test_the_end_is_not_used_to_select_the_start(self):
        held = np.ones(80, bool)
        ok = held.copy()
        near = np.ones(80)
        self.assertEqual(list(room.windows(held, near, ok)), [(7, 80)])
        held[9:20] = False
        self.assertEqual(list(room.windows(held, near, ok)), [(7, 9), (27, 80)])

    def test_a_closing_gap_is_measured_in_past_ticks(self):
        held = np.ones(80, bool)
        gap = np.full(80, 1.65)
        self.assertEqual(list(room.windows(held, gap, held)), [])
        gap[26:] = 1.25
        self.assertEqual(list(room.windows(held, gap, held)), [(26, 80)])
