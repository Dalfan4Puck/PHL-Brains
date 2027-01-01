"""A drop can precede the next observation. Do not charge a skater for that interval."""

import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc

from research.duel import lossread


class SeenTest(unittest.TestCase):
    def setUp(self):
        self.seen = np.array([49, 52, 56, 59, 62, 66, 69])
        self.owner = np.r_[np.zeros(57), np.full(57, -1)]
        self.read = np.eye(3)[[1, 1, 1, 0, 0, 0, 0]]

    def test_skater_sees_latest_completed_tick(self):
        (row,) = lossread.drops(self.owner, 0, self.seen, self.read)
        self.assertEqual((row["prior"], row["tick"], row["decision"]), (56, 57, 60))
        self.assertTrue(row["priorHigh"] and row["right"])
        self.assertFalse(row["missed"])
        self.assertEqual(row["nextOwner"], "truncated")
        self.assertEqual(row["stale"], 0)

    def test_stale_window_finishes_with_next_command(self):
        self.owner[self.owner == 0] = 5
        self.owner[60:] = 0
        self.read[3:5] = [0, 1, 0]
        self.read[5:] = [0, 0, 1]
        (row,) = lossread.drops(self.owner, 5, self.seen, self.read)
        self.assertEqual(row["nextOwner"], "rival")
        self.assertEqual(row["stale"], 7)
        self.assertEqual(lossread.summary([row])["before"], 1)

    def test_returned_before_observation_and_end(self):
        self.owner[59:] = 0
        (row,) = lossread.drops(self.owner, 0, self.seen, self.read)
        self.assertEqual(row["status"], "returned")
        self.assertEqual(row["nextTick"], 2)
        self.owner[69:] = -1
        self.owner[:69] = 0
        (row,) = lossread.drops(self.owner, 0, self.seen[:-1], self.read[:-1])
        self.assertEqual(row["status"], "ended")

    def test_gave_puck_away_is_different_from_called_loose(self):
        self.owner[57:] = 5
        (row,) = lossread.drops(self.owner, 0, self.seen, self.read)
        self.assertFalse(row["right"])
        self.assertFalse(row["missed"])
        self.assertEqual(row["nextTick"], 0)
        self.assertEqual(row["initial"], "rival")
        self.owner[:28] = -1
        self.assertFalse(list(lossread.drops(self.owner, 0, self.seen, self.read)))

    def test_bad_seat_and_tape(self):
        for us, seen in [(3, self.seen), (0, self.seen[::-1])]:
            with self.assertRaises(ValueError):
                list(lossread.drops(self.owner, us, seen, self.read))
