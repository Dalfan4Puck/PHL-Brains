import itertools
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from examples import strikes
from phl_brains.sensors import FIELDS

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "NumPy for the shot trials")
class WristTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = strikes.load()

    def test_dataset(self):
        g, x, a, z = self.data.values()
        self.assertEqual(strikes.INPUT[:160], FIELDS)
        self.assertEqual(len(set(strikes.INPUT)), 164)
        np.testing.assert_array_equal(a[0], [0, 0])
        np.testing.assert_array_equal(a[1:], list(itertools.product([-5, -2, 0, 2, 5], [-3, 0, 3])))
        np.testing.assert_array_equal(g[:, 4], (10 * g[:, 3] + 1) // 3)
        np.testing.assert_array_equal(g[:, 5], g[:, 0] >= 95)
        self.assertEqual(set(g[:, 2]), {3, 5, 8})
        self.assertEqual(set(g[:, 0]), set(range(59, 104)))
        self.assertEqual(len(set(zip(g[:, 1], g[:, 2]))), 1584)
        self.assertEqual(len(set(g[:, 1])), 651)
        check = g[:, 5].astype(bool)
        self.assertEqual(check.sum(), 327)
        self.assertFalse(set(g[check, 1]) & set(g[~check, 1]))
        self.assertTrue(np.all(x[:, FIELDS.index("close_control")] == 1))
        self.assertTrue(np.all(np.isin(z[:, :, :5], (0, 1))))
        self.assertTrue(np.all(np.diff(z[:, :, :5], axis=-1) <= 0))
        self.assertFalse(z[z[:, :, 7] <= 0, 1:5].any())
        np.testing.assert_array_equal(z[:, :, 7] == -100, z[:, :, 0] == 0)
        # Keeping a single constant aim and preserving the substeps are different interventions.
        self.assertGreater(int(np.sum(z[:, 0, 2] != z[:, 8, 2])), 0)

    def test_pairing(self):
        g, x, _, z = self.data.values()
        check = g[:, 5].astype(bool)
        y = z[check]
        np.testing.assert_array_equal(y[:, 0, :5].sum(0), [327, 317, 141, 68, 4])
        zero = np.zeros(len(y), int)
        np.testing.assert_array_equal(strikes.select(y, zero), y[:, 0])
        for bad in [zero - 1, zero + 16, zero[1:], zero.astype(float), zero.astype(bool), zero[:, None]]:
            with self.assertRaises(ValueError):
                strikes.select(y, bad)
        policy = strikes.fit(x[~check], z[~check])
        estimate = policy(x[check])
        self.assertEqual(strikes.select(y, estimate).shape, y[:, 0].shape)
        # Predictions are local and don't use the artificial clock.
        short = x[check][::-1].copy()
        short[:, :2] = 10000.0
        np.testing.assert_array_equal(estimate[::-1], policy(short))

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "bad.npz"
            f.write_bytes(b"unreadable")
            with mock.patch.object(strikes, "FILE", f):
                with self.assertRaisesRegex(ValueError, "Unexpected shot data"):
                    strikes.load()
