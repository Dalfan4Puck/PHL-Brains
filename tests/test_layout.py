from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc


from research.duel import layout, pool


class SharedLayout(unittest.TestCase):
    def test_partial_rotation_matches_full(self):
        rng = np.random.default_rng(111)
        d = dict(
            people=rng.integers(-90, 90, (4, 34, 10, 29), dtype="i4"),
            roles=rng.integers(0, 2, (4, 10)),
            hand=rng.choice([-1, 1], (4, 10)),
            puck=rng.integers(30, size=(4, 34, 6)),
            focus=np.array([5, 0, 5, 5]),
            game=np.array([13, 24, 24, 25]),
        )
        whole = pool.opposite(d, slice(None))
        for k in range(len(d["game"])):
            for flip in [0, 1]:
                part, j = layout.frame(d, k, flip)
                for key, value in part.items():
                    np.testing.assert_array_equal(value[j], (whole if flip else d)[key][k])

    def test_concurrent_first_reader_and_damaged_cache(self):
        a = np.arange(800, dtype="i4").reshape(2, 4, 10, 10)
        with TemporaryDirectory() as root:
            p = Path(root)

            def one(_):
                data = layout.shared(a, p)
                np.testing.assert_array_equal(data, a)
                if isinstance(data, np.memmap):
                    self.assertFalse(data.flags.writeable)

            with ThreadPoolExecutor(max_workers=3) as tasks:
                list(tasks.map(one, range(6)))
            self.assertFalse(list(p.glob("*.partial")))
            files = list(p.glob("*.npy"))
            if not files:
                self.skipTest("Volume has no atomic cache support")
            self.assertEqual(len(files), 1)
            with files[0].open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"\x01")
            with self.assertRaisesRegex(ValueError, "changed"):
                layout.shared(a, p)

    def test_bad_bank(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                layout.shared(np.zeros((4, 4, 10, 5), "f"), Path(root))
