"""Diagnostics for which player reached the puck first."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("numpy"), "Uses NumPy")
class Race(unittest.TestCase):
    def test_who_arrives_first_and_keeps_it(self):
        import numpy as np

        from research.response.compare import race

        owner = np.full(275, -1)
        touches = np.zeros((275, 10, 2))
        owner[11:24] = 5
        owner[88:190] = 0
        touches[88, 0] = [1, 0.05]
        # Proximity alone is insufficient.
        self.assertEqual(race(owner, touches, 0), {"won2s": 1, "lost2s": 0, "secured2s": 1, "open2s": 0})
        touches[11, 5] = [1, 0.2]
        self.assertEqual(race(owner, touches, 0)["lost2s"], 1)
        self.assertEqual(race(owner, touches, 5)["secured2s"], 0)
        # A late recovery may continue through the end of the two-second window.
        touches[:] = 0
        touches[199, 5] = [1, 0.1]
        owner[199:249] = 5
        self.assertEqual(race(owner, touches, 5)["secured2s"], 1)
        self.assertEqual(race(owner, touches, 0, window=199)["open2s"], 1)
