import unittest
from unittest.mock import patch

from examples import follow, strikes

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "NumPy for the continuation tables")
class ShotCommands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = strikes.load()
        cls.data = follow.load()

    def test_original_requests_and_timing(self):
        u, w, t = self.data.values()
        np.testing.assert_array_equal(u[:, 0, 5:], self.trials["obs"][:, -7:-4])
        n = (t > 0).sum(0)
        np.testing.assert_array_equal(n, [1584, 1581, 1569, 1543, 1501])
        self.assertFalse(((t[:, :-1] == 0) & (t[:, 1:] != 0)).any())
        cadence = self.trials["groups"][:, 3, None] + np.arange(5)
        np.testing.assert_array_equal(t, np.where(t, np.array([3, 4, 3])[cadence % 3], 0))
        self.assertFalse(u[t == 0].any())
        active = np.arange(4) < t[:, :, None]
        self.assertFalse(w[~active].any())
        np.testing.assert_array_equal(w[..., 0], active * w[:, :, 0, 0, None])
        self.assertFalse(w[w[..., 0] == 0].any())

    def test_only_decision_zero_changes(self):
        u, w, t = self.data.values()
        for row in (0, 30, int(np.argmin(t.sum(1))), int(np.argmin(w[:, 0, 0, 0]))):
            base = list(follow.path(row, 0, self.trials, self.data))
            self.assertEqual(len(base), np.count_nonzero(t[row]))
            np.testing.assert_array_equal(base[0][1], u[row, 0])
            if base[0][2] is not None:
                np.testing.assert_array_equal(base[0][2], w[row, 0, : t[row, 0], 1:])
            for arm in range(1, 16):
                seq = list(follow.path(row, arm, self.trials, self.data))
                self.assertEqual(len(seq), len(base))
                for i, ((n, a, b), (m, c, d)) in enumerate(zip(seq, base, strict=True)):
                    self.assertEqual(n, m)
                    np.testing.assert_array_equal(a[:6], c[:6])
                    self.assertEqual(b is None, d is None)
                    if i:
                        np.testing.assert_array_equal(a, c)
                        if b is not None:
                            np.testing.assert_array_equal(b, d)
                    elif b is not None:
                        np.testing.assert_array_equal(b[:, 0], d[:, 0])
                        np.testing.assert_array_equal(b[:, 1:], np.tile(a[6:], (n, 1)))
        with self.assertRaises(IndexError):
            list(follow.path(-1, 0, self.trials, self.data))
        with patch.object(follow, "SHA256", "0" * 64), self.assertRaises(ValueError):
            follow.load()
