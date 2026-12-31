import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc

from research.duel import finish, review


def hit(first, end, safe):
    theirs = np.arange(140) < 20
    ours = (np.arange(140) >= first) & (np.arange(140) < end)
    depth = np.full(140, 27.0)
    danger = np.full(140, 4.0)
    if safe:
        danger[49] = -0.4
    contacts = np.arange(140) == 20
    blocked = np.zeros(140, bool)
    behind = np.ones(140, bool)
    (state,) = review.disruptions(theirs, ours, contacts, blocked, depth, danger, behind)
    return state, ours, theirs, depth, danger


class PaymentTime(unittest.TestCase):
    def test_later_holding_proves_safety(self):
        h, a, b, d, v = hit(35, 86, False)
        self.assertTrue(h["safe"])
        self.assertEqual(finish.moments(h, False, a, b, d, v), [(34, 0.04), (84, 0.09), (84, 0.30)])

    def test_sideways_clear_without_takeaway(self):
        h, a, b, d, v = hit(25, 42, True)
        self.assertFalse(h["held"])
        self.assertEqual(finish.moments(h, True, a, b, d, v), [(34, 0.04), (49, 0.09), (49, 0.29)])

    def test_still_lose_a_brief_hold(self):
        h, a, b, d, v = hit(42, 91, False)
        self.assertEqual(finish.moments(h, False, a, b, d, v), [(34, 0.04)])

    def test_held_after_a_return_is_excluded(self):
        h, a, b, d, v = hit(52, 107, False)
        b[50] = True
        with self.assertRaises(ValueError):
            finish.moments(h, False, a, b, d, v)

    def test_short_window_does_not_earn_a_bonus(self):
        h, a, b, d, v = hit(28, 60, True)
        with self.assertRaises(ValueError):
            finish.moments(h, True, a[:49], b[:49], d[:49], v[:49])
