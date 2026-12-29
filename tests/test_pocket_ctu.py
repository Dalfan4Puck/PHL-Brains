import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    np = None
else:
    from research.pocket_ctu import run


@unittest.skipIf(np is None, "Requires NumPy")
class PocketTest(unittest.TestCase):
    def test_start_and_end_are_separate(self):
        a = np.zeros((4, 6, 46, 41), "f")
        a[..., 10] = 1
        a[:, :, 0, 30] = np.array([1, -1, 0, 1])[:, None]
        a[:, :, 0, 31] = 1
        a[:, 2, -1, 30] = 1
        a[3, 3, 0, 25] = 1
        d = dict(
            game=np.array([89, 85, 87, 89], dtype="i1"),
            obs=a,
            move=np.zeros((4, 6, 45, 8), "f"),
            custody=np.zeros((4, 6, 150), bool),
        )
        d["custody"][0, :, -15:] = True
        rows = {k: (n, own, ready) for k, n, own, ready in run.split(d)}
        self.assertEqual(rows["Both"][0], 2)
        self.assertEqual(rows["Stick"][0], 1)
        self.assertEqual(rows["Both G089"][0], 1)
        self.assertEqual(rows["Both"][1][2], 0.5)
        self.assertEqual(rows["Both"][2][2], 0.0)

    def test_bad_pocket_input(self):
        with TemporaryDirectory() as f:
            path = Path(f) / "pocket-inputs.npz"
            path.write_bytes(b"short")
            with self.assertRaises(ValueError):
                run.arrays(path.name, Path(f), True)
            self.assertEqual(path.read_bytes(), b"short")
