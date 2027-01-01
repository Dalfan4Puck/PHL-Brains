import unittest
from types import SimpleNamespace

import numpy as np

from research.duel import available, carryover as c, native


class TestHistory(unittest.TestCase):
    def test_previous_touch_includes_no_future_commands(self):
        trace = np.zeros((80, 5), int)
        trace[44, 1] = 1
        trace[49, 0] = 1
        trace[50:, 1] = 1
        cuts = np.array([0, 40, 80])
        self.assertEqual(available.age_at(trace, cuts, 0, 2, 3), 6)
        self.assertEqual(available.age_at(trace, cuts, 1, 1, 3), 6)
        trace[4, 1] = 1
        with self.assertRaises(ValueError):
            available.age_at(trace, cuts, 1, 1, 3)

    def test_equivalent_to_uncut_history(self):
        p = np.zeros((80, 6), "f")
        b = np.zeros((80, 10, 48), "f")
        for i in (0, 5):
            b[:, i, 0] = 1
            b[:, i, 28] = 1
            b[:, i, 24] = -1.328
        b[43, 0, 3] = 1
        p[41, 1] = 1
        p[43, 3] = 18
        for age in (1, 11, 30, 31):
            for event in (None, 0, 4, 23):
                for owner in (0, 5):
                    h = np.zeros((80, 10, 8), "f")
                    h[40 - age, owner, :2] = [1, 0.02]
                    if event is not None:
                        h[40 + event, 5 - owner, :2] = [1, 0.01]
                        h[40 + event + 2, 5 - owner, 7] = 1
                    ref = c.score.custody(p, b, h)
                    old = h.copy()
                    got, reset = c.resume_owner(p[40:], b[40:], h[40:], 0, 1 if owner == 0 else 2, age)
                    np.testing.assert_array_equal(old, h)
                    np.testing.assert_array_equal(ref[40:], got)
                    np.testing.assert_array_equal(reset, c.score.custody(p[40:], b[40:], h[40:]))
        with self.assertRaises(ValueError):
            c.resume_owner(p, b, h, 0, 1, 0)

    def test_offset_clocks_preserve_original_samples(self):
        for phase in range(3):
            raw = np.zeros((40, 623), "f")
            raw[:, 4] = np.arange(40) / 10
            items = raw[:, 19:619].reshape(40, 10, 60)
            items[:, 0, 0] = items[:, 0, 28] = 1
            items[:, 0, 24] = -1.328
            frames = [SimpleNamespace()]
            expected = np.zeros(40)
            start = 0
            for k in range(12):
                last = start + c.timing(k + phase)
                items[start:last, 0, 50] = 1
                items[start:last, 0, 51] = 0.01
                frames.append(SimpleNamespace(b=items[last - 1, :, :48], f=raw[last - 1, :19]))
                expected[start] = 1
                start = last
            b, h = c.samples(frames, raw, phase)
            np.testing.assert_array_equal(h[:, 0, 0], expected)
            z = c.measured(frames, raw, 0, 1, 12, phase)
            self.assertEqual(z.shape, (len(c.FIELDS),))
            self.assertEqual(z[-1], phase)
            if not phase:
                np.testing.assert_array_equal(
                    z[-len(native.MEASURES) - 2 : -2], native.outcomes(frames, raw, 0, 1)
                )
            with self.assertRaises(ValueError):
                c.samples(frames, raw, (phase + 1) % 3)
