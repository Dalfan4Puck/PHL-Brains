"""The public splits, the two clocks of the shot and the five full-rate clips."""

import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.drive import duels, web
    from research.drive import run


@unittest.skipIf(np is None, "Requires NumPy")
class DriveGamesTests(unittest.TestCase):
    def test_eight_game_recount(self):
        d = run.data()
        np.testing.assert_array_equal(np.unique(d["game"]), np.arange(113, 121))
        a, b = (run.measure(d["results"][:, i], d["starts"][:, i])[0] for i in range(2))
        self.assertEqual(a.sum(0).tolist(), [146, 66, 94, 44, 72, 39, 75])
        self.assertEqual(b.sum(0).tolist(), [197, 75, 136, 57, 122, 63, 105])
        self.assertEqual(int((a[:, 4] & ~b[:, 4]).sum()), 17)
        for g in np.unique(d["game"]):
            mask = d["game"] == g
            self.assertGreater(b[mask, 4].sum(), a[mask, 4].sum())

    def test_timing_excludes_no_swing_and_zero_latency(self):
        y = np.zeros((6, 10))
        y[:, 2] = 1
        y[:, 5] = [32, 32, 32, 32, 32, 31.99]
        y[:, 7] = [21, 22, 3, 4, 1, 4]
        flags, _ = run.measure(y, np.array([1, 1, 1, 1, -1, 1]))
        self.assertEqual(flags[:, 4].tolist(), [True, False, False, True, False, False])

    def test_public_films(self):
        self.assertEqual(web.TARGET.read_text(encoding="ascii"), web.build())
        text = web.TARGET.with_name("swings.js").read_text(encoding="ascii").strip()
        self.assertTrue(text.startswith("window.DRIVE_GAMES=") and text.endswith(";"))
        clips = json.loads(text.split("=", 1)[1][:-1])["clips"]
        self.assertEqual([c["shift"] for c in clips], [3, 9, 10, 12, 12])
        self.assertEqual(
            [c["shot"] and c["shot"]["result"] for c in clips], ["keeper", "keeper", None, "keeper", "goal"]
        )
        for c in clips:
            self.assertGreater(len(c["track"]), c["swing"] - c["first"])
            self.assertTrue(np.isfinite(np.asarray(c["track"])).all())

    def test_bad_download_is_never_used(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "drive-reads.npz"
            with self.assertRaises(FileNotFoundError):
                duels.sensors(folder)
            path.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                duels.sensors(folder, fetch=True)
            self.assertEqual(path.read_bytes(), b"truncated")
