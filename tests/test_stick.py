import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "NumPy to inspect physics")
class StickTables(unittest.TestCase):
    def test_clock_and_split(self):
        from examples.stick import COL, HEADER, TABLES, load

        self.assertEqual(len(COL), len(HEADER))
        for name in TABLES:
            a = load(name)

            def col(k):
                return a[:, COL[k]]

            self.assertEqual(len(a), TABLES[name][0])
            starts = np.flatnonzero(col("tick") == 0)
            self.assertEqual(len(starts), {"free": 320, "contact": 640, "holds": 144}[name])
            decisions = 60 if name == "holds" else 36
            frames = decisions * 10 // 3
            self.assertEqual(set(col("hand")), {-1, 1})
            for i, (start, stop) in enumerate(zip(starts, [*starts[1:], len(a)], strict=True)):
                rows = a[start:stop]
                self.assertTrue(np.array_equal(rows[:, COL["tick"]], np.arange(len(rows))))
                self.assertTrue(np.all(rows[:, :4] == rows[0, :4]))
                self.assertEqual(rows[0, 0], i)
                if name == "holds":
                    from examples.stick.retention import design

                    group, hand, face, speed, style, roll = design(i)
                    self.assertEqual(rows[0, 1], int(group % 4 == group // 4 % 4))
                    self.assertEqual(rows[0, 2], style)
                    self.assertEqual(rows[0, 3], hand)
                    self.assertEqual(rows[0, COL["body_vz"]], speed)
                    self.assertTrue(np.all(rows[1:, COL["roll"]] == roll))
                    self.assertTrue(np.all(rows[:, COL["actual_roll"]] == roll))
                    self.assertEqual(np.sign(roll * hand * face), i % 3 - 1)
                else:
                    self.assertEqual(rows[0, 1], int((i // 4) % 5 == 4))
                    self.assertEqual(rows[0, 2], i // 160)
                    self.assertEqual(rows[0, 3], 1 if i % 2 == 0 else -1)
                self.assertGreaterEqual(len(rows), frames + 1)
                self.assertEqual(rows[0, COL["decision"]], -1)
                step = rows[:, COL["decision"]]
                self.assertTrue(
                    np.array_equal(
                        np.flatnonzero(rows[:, COL["substep"]] == 1), np.flatnonzero(np.diff(step) > 0) + 1
                    )
                )
                self.assertTrue(np.all(rows[:, COL["tail"]] == (step >= decisions)))
                ends = np.arange(decisions)
                self.assertTrue(
                    np.array_equal(
                        np.where(
                            rows[1 : frames + 1, COL["substep"]] == rows[1 : frames + 1, COL["steps"]]
                        )[0]
                        + 1,
                        (10 * (ends + 1) + 1) // 3,
                    )
                )
                taps = np.flatnonzero(rows[:, COL["touch"]])
                if len(taps):
                    self.assertIn(name, {"contact", "holds"})
                    self.assertLessEqual(taps[-1] + 50, len(rows) - 1)
            self.assertTrue(np.all(col("back") + col("fore") <= col("touch")))
            self.assertTrue(np.all(np.abs(col("actual_yaw")) <= 92.51))
            self.assertTrue(np.all(np.abs(col("actual_roll")) <= 4))
            self.assertTrue(np.all(col("impulse") >= 0))
            for part in ["body", "stick", "puck"]:
                q = np.stack([col(part + "_q" + axis) for axis in "xyzw"], axis=-1)
                self.assertTrue(np.allclose(np.linalg.norm(q, axis=1), 1, atol=5e-4))
            if name == "contact":
                self.assertTrue(all(np.any(col("touch")[col("style") == k]) for k in range(4)))
                self.assertTrue(col("fore").sum() > 0 and col("back").sum() > 0)

    def test_matched_roll(self):
        from examples.stick import COL, load
        from examples.stick.retention import measure

        rows = load("holds")
        init = rows[rows[:, COL["tick"]] == 0]
        self.assertEqual(init[:, COL["check"]].sum(), 36)
        for part in ("body_", "blade_", "puck_"):
            start = init[:, [COL[part + c] for c in "xyz"]].reshape(24, 6, 3)
            self.assertLess(np.ptp(start, axis=1).max(), 1e-5)
        total = measure(rows)[:, :, :, 0]
        self.assertEqual(total.shape, (24, 2, 3))
        self.assertTrue(np.allclose(total.mean(axis=(0, 1)), [1.1154, 1.2721, 1.2883], atol=5e-5))
        self.assertEqual((total[:, :, 0] > total[:, :, 1]).sum(), 7)

    def test_aim_measurement(self):
        from examples.stick import COL, load
        from examples.stick.check import error

        rows, dist = error(load("free"))
        self.assertTrue(np.all(rows[:, COL["decision"]] >= 2))
        self.assertTrue(np.all(rows[:, COL["substep"]] == rows[:, COL["steps"]]))
        pick = (rows[:, COL["check"]] == 1) & (rows[:, COL["style"]] == 0)
        self.assertEqual(pick.sum(), 32 * 34)
        self.assertAlmostEqual(float(np.median(dist[pick]) * 100), 4.64, places=2)

    def test_unsafe_or_bad_arrays_are_rejected(self):
        from examples.stick import load

        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "free.npz"
            for bad in [np.ones((2, 75), "f"), np.full((3, 77), np.inf, "f"), np.array([None], object)]:
                np.savez_compressed(dest, rows=bad)
                with self.assertRaises(ValueError):
                    load("free", directory)
            with self.assertRaises(ValueError):
                load("missing", directory)
