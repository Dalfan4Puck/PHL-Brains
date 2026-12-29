"""Local checks of the release tables. No game, accounts or downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from research.flight import bank, finalists


@unittest.skipIf(np is None, "Requires NumPy")
class SwingBanks(unittest.TestCase):
    def table(self, spec):
        return {key: np.zeros(size, dtype) for key, (dtype, size) in spec.items()}

    def test_sources(self):
        for n, size in ((24, 105), (22, 487), (16, 327)):
            d = bank.source(n)
            test = bank.rows(d, n, "check")
            train = bank.rows(d, n, "train")
            self.assertEqual(len(test), size)
            both = np.concatenate([train, test])
            np.testing.assert_array_equal(np.sort(both), np.arange(len(d["obs"])))
            if n != 22:
                continue
            chosen = bank.rows(d, n, "train156")
            self.assertTrue(np.isin(chosen, train).all())
            self.assertEqual(len(chosen), 156)
            self.assertTrue(np.all(np.diff(chosen) > 0))
            self.assertEqual(np.max(d["game"][chosen]), 84)
            count = np.unique(
                np.column_stack([d["game"][chosen], d["source"][chosen]]), axis=0, return_counts=True
            )[1]
            np.testing.assert_array_equal(count, np.full(52, 3))
            np.testing.assert_array_equal(np.union1d(chosen, bank.rows(d, n, "rest")), train)

    def test_complete_pairs(self):
        a = self.table(bank.signature(3, 22))
        ix = a["row"][:] = np.arange(3)
        a["stable"][:] = 1
        a["ticks"][:] = 110
        a["goal"][:2, 3, 0] = 1
        a["censored"][2, 3] = 1
        a["release"][:, 3, 1] = 1
        a["release"][:, 3, 5] = 36
        a["release"][:, 3, 7] = [18, 19, 20]
        a["drift"][1, 3, 0] = 0.03
        a["stable"][1, 3] = 0
        bank.validate(a, ix, 22)
        result = bank.selection(a, [3] * 3)
        np.testing.assert_array_equal(result["complete"], [1, 0, 0])
        np.testing.assert_array_equal(result["quick"], [1, 0, 0])
        np.testing.assert_array_equal(result["power"], [1, 1, 0])
        for bad in ([1, 2], [-1] * 3, [22] * 3, [3.0] * 3):
            with self.assertRaises(ValueError):
                bank.selection(a, bad)
        a["goal"][2, 3, 0] = 1
        with self.assertRaises(ValueError):
            bank.validate(a, ix, 22)

    def test_finalist_eligibility(self):
        a = self.table(finalists.signature(2))
        a["row"][1] = 3
        a["stable"][:] = 1
        a["complete"][:] = 1
        finalists.validate(a)
        a["request_error"][0] = 0.1
        with self.assertRaises(ValueError):
            finalists.validate(a)
        a["complete"][0] = 0
        finalists.validate(a)
        a["drift"][1, 0, 2] = 0.02
        with self.assertRaises(ValueError):
            finalists.validate(a)
        a["complete"][1, 0] = a["stable"][1, 0] = 0
        finalists.validate(a)
        a["flags"][1, 2, 0] = 1
        with self.assertRaises(ValueError):
            finalists.validate(a)

    def test_refuse_corrupt_local_cache(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                finalists.data(p)
            file = p / "drive-finalists.npz"
            file.write_bytes(b"wrong data")
            with self.assertRaises(ValueError):
                finalists.data(p)
            self.assertEqual(file.read_bytes(), b"wrong data")

    def test_drive_uses_only_current_inputs(self):
        data = bank.source(22)
        ix = bank.rows(data, 22, "check")[:10]
        pick = bank.drive(data["obs"][ix], data["arms"][ix], data["spin"][ix])
        np.testing.assert_array_equal(pick, [5, 10, 11, 4, 8, 2, 4, 2, 4, 12])
