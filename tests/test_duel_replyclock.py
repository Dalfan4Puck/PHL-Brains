import unittest

import numpy as np

from research.duel import glide, replyclock as c


class ClockTest(unittest.TestCase):
    def test_first_read_includes_no_next_outcome(self):
        owner = np.r_[np.full(8, 5), np.zeros(2), np.full(100, -1)]
        starts = c.clock(33)
        for n, phase in ((1, "past"), (2, "next"), (3, "later")):
            m = owner.copy()
            m[8:12] = -1
            m[8 : 8 + n] = 0
            row = c.response(8, m, 0, False, starts, [])
            self.assertEqual((row["read"], row["duration"], row["phase"]), (10, n, phase))
        self.assertEqual(c.response(10, owner, 0, False, starts, [])["read"], 13)

    def test_later_control_does_not_undo_a_return(self):
        owner = np.r_[np.full(3, 0), 5, 5, 0, np.full(99, 5)]
        for t, k in [(0, "lead"), (3, "at"), (4, "after"), (7, "none")]:
            row = c.response(3, owner, 5, False, c.clock(32), [t])
            self.assertEqual((row["returnTick"], row["duration"], row["pullTime"]), (2, 2, k))
        with self.assertRaises(ValueError):
            c.response(3, owner, 5, True, c.clock(32), [])
        self.assertFalse(c.response(3, owner[:52], 5, False, c.clock(16), [])["full"])

    def test_first_changed_request(self):
        z = np.zeros((12, 93), "f")
        z[3:6, 89] = -11
        z[3:6, 91] = [1, 2, 3]
        z[4:6, 92] = 1
        z[8:11, 89] = -4
        z[8:11, 92] = 1
        self.assertEqual(c.changes(z, c.clock(len(z))), [13])
        self.assertEqual(c.changes(z[:, :89], c.clock(len(z))), [])
        z[5, 91] = 7
        with self.assertRaises(ValueError):
            c.changes(z, c.clock(len(z)))


class GlideTest(unittest.TestCase):
    def sample(self, n=6):
        o = np.zeros((n, 92), "f")
        o[:, 2] = 7.5
        o[:, 86] = 3
        o[:, 31] = 24
        o[:, 34] = -47
        belief = np.tile([0.05, 0.85, 0.10], (n, 1))
        return o, belief

    def test_prevents_interference(self):
        o, b = self.sample()
        o[1, 86] = 1
        o[2, 31] = 9
        o[3, 2] = 3.5
        o[4, 84] = -15
        b[5] = [0.10, 0.20, 0.70]
        np.testing.assert_array_equal(glide.active(o, b), [1, 0, 0, 0, 0, 0])

    def test_separate_moments_and_splits(self):
        o, b = self.sample(30)
        row = dict(
            raw=o, pred=b, tick=np.arange(30), route=np.tile([7, 15, 5], (30, 1)), seat=np.ones(30)
        )
        state = {}
        rng = np.random.default_rng(111)
        selected = glide.choose(row, rng, state)
        self.assertEqual(len(selected), 6)
        self.assertTrue(all(i >= 3 and i % 3 == 0 for i in selected))
        self.assertEqual(glide.choose(row, rng, state), [])
        row["route"][0, 0] = 8
        with self.assertRaises(ValueError):
            glide.choose(row, rng, {})

    def test_reset_cannot_award_free_possession(self):
        raw = np.zeros((40, 623), "f")
        h = np.zeros((40, 10, 8), "f")
        b = np.zeros((40, 10, 48), "f")
        b[:, 0, 0] = 1
        b[:, 0, 28] = 1
        b[:, 0, 24] = -1.328
        b[:, 0, 11] = 6
        raw[:, 7] = 6
        self.assertEqual(glide.measure(raw, b, h, 0)[4], 0)
        h[35, 0, :2] = [1, 0.02]
        out = glide.measure(raw, b, h, 0)
        self.assertEqual(list(out[3:]), [0, 5, 5, 0, 0, 0])
        b[:, 0, 4] = 4
        b[:, 0, 22] = 4
        self.assertEqual(list(glide.measure(raw, b, h, 0)[3:]), [10, 0, 0, 0, 0, 10])
