"""Regression tests for a fair loose-puck race and end of a chosen stride."""

import unittest

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import freecourse, freeice, meetstride, mind


class Races(unittest.TestCase):
    def test_bridge_does_not_extend_possession(self):
        clock = np.r_[np.full(24, 5), -1, np.full(24, 5), 0, np.full(50, 5)]
        m = freeice.measure(clock, 5, True)
        self.assertEqual(m[:6], [True, False, False, 24, True, False])

    def test_prior_touch_or_already_carrying(self):
        for slot in (0, 5):
            for status in (True, False):
                a = freeice.measure(np.r_[-1, np.full(50, slot), 5 - slot], slot, status)
                self.assertEqual(a[1:3], [status, status])
            r = freeice.measure(np.r_[np.full(25, 5 - slot), -1, np.full(50, slot)], slot, True)
            self.assertEqual(r[1:], [False, False, 0, True, True, 26, True])

    def test_clock_threshold(self):
        self.assertTrue(freeice.measure(np.full(25, 0), 0, True)[1])
        self.assertFalse(freeice.measure(np.full(24, 0), 0, True)[1])
        for v in ([-2, 5], [1], []):
            with self.assertRaises(ValueError):
                freeice.measure(np.array(v), 5, True)

    def test_repeat_drift(self):
        scores = np.zeros((4, 9, len(freeice.FIELDS)))
        scores[0, -1, freeice.F("first25")] = 1
        scores[1, -1, freeice.F("ownTicks")] = 11
        scores[2, -1, freeice.F("ownTicks")] = 10
        scores[3, 2, freeice.F("freeBefore")] = 1
        self.assertEqual(freeice.aligned(scores).tolist(), [False, False, True, False])

    def test_selection_needs_no_labels(self):
        # No inferred replay owner or future samples. Every body is away from a low puck.
        d = dict(
            game=np.array([1, 7, 8, 20]),
            even=np.array([True, True, True, False]),
            puck=np.zeros((4, 1, 6)),
            body=np.zeros((4, 1, 10, 13)),
        )
        for k in (0, 7):
            d["body"][:, :, 0:5, k] = 3 * 500
            d["body"][:, :, 5:, k] = -5 * 500
        rows = freecourse.candidates(d)
        self.assertEqual([row[0] for row in rows], [0, 1])
        self.assertTrue(all({i, j} == {0, 5} for _, i, j, _ in rows))
        d["body"][0, 0, 0, 7] = 0.6 * 500
        self.assertEqual(len(freecourse.candidates(d)), 1)


class OnIce(unittest.TestCase):
    def setUp(self):
        self.view = np.zeros((1, 152), "f")
        self.view[0, [10, 14, 16, 17, 29, 31, 34]] = [-1, 1, 4, 4, 2, 30, -30]
        self.belief = np.zeros((1, 11 + len(mind.HORIZONS) * 2), "f")
        self.belief[0, 0] = 0.85
        self.player = meetstride.Approach(lambda _: 1)
        self.regular = np.zeros((4, 8), "f")
        self.regular[0, 5:] = [3, 7, -8]

    def play(self):
        action = self.regular.copy()
        self.player.skate(self.view, self.view, self.view, self.belief, self.regular[:1], action)
        applied, changed = self.player.reach(self.view, self.regular[:1], action[:1])
        self.assertFalse(changed)
        np.testing.assert_array_equal(applied[0, 5:], self.regular[0, 5:])
        np.testing.assert_array_equal(action[1:], self.regular[1:])
        return action[0, 0]

    def test_stops_on_contact_or_new_read(self):
        for mark in ("estimate", "contact", "fall"):
            self.setUp()
            self.assertEqual([self.play() for _ in range(3)], [0, 0, 1])
            if mark == "estimate":
                self.belief[0, 0] = 0.35
            else:
                self.view[0, 29 if mark == "contact" else 9] = 0.4 if mark == "contact" else 1
            self.assertEqual(self.play(), 0)
            self.belief[0, 0] = 0.8
            self.view[0, [9, 29]] = [0, 2]
            self.assertEqual(self.play(), 0)

    def test_no_request_near_goal(self):
        self.view[0, 31] = 6
        for _ in range(6):
            self.assertEqual(self.play(), 0)
        self.assertIsNone(self.player.first)

    def test_both_hands_release_and_reset(self):
        for sign in (1, -1):
            self.player.reset()
            self.view[0, 10] = sign
            self.assertEqual([self.play() for _ in range(12)], [0, 0] + [-sign] * 8 + [0, 0])
            self.assertEqual(self.player.edits, 8)
            self.assertEqual(self.player.first[0], 2)
            self.assertTrue(np.isfinite(self.player.first[1]).all())
