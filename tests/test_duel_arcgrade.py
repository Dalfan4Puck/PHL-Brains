import unittest
import numpy as np
from research.duel import arcgrade, repoke


class MotionComparison(unittest.TestCase):
    def sample(self):
        z = np.zeros((4, 8, len(repoke.FIELDS)), "f")
        z[:, :, repoke.FIELDS.index("clock")] = 400
        z[:, 1:7, repoke.FIELDS.index("reversals")] = 1
        edits = np.ones((4, 8))
        edits[:, (0, 7)] = 0
        edits[0, 1] = 0
        return dict(
            x=np.zeros((4, 159), "f"),
            scores=z,
            route=np.array([[1, 0, 0, 10], [7, 0, 0, 12], [1, 0, 0, 484], [3, 3, 0, 386]]),
            changes=edits,
            step=np.ones(4),
            side=np.zeros(4),
            translated=np.zeros(4),
        )

    def test_held_games_never_enter_motion_comparison(self):
        a, b = self.sample(), self.sample()
        b["scores"][0, 2, repoke.FIELDS.index("reversals")] = 0
        b["scores"][3, 0, repoke.FIELDS.index("own")] = 0.5
        r = arcgrade.paired(a, b)
        self.assertEqual(r["overlap"], 2)
        self.assertEqual(r["aligned"], 1)
        self.assertEqual(r["curve"]["all"]["n"], 6)
        self.assertEqual(r["curve"]["active"]["n"], 5)
        self.assertEqual(r["curve"]["active"]["sharpPerTry"], 0.8)
        self.assertEqual(r["previous"]["active"]["sharpPerTry"], 1)

    def test_no_pass_by_selecting_one_repetition(self):
        stats = dict(
            previous=dict(active=dict(n=6, sharpPerTry=0.5)),
            curve=dict(active=dict(n=6, sharpPerTry=0.4)),
        )
        a = dict(laterOwn=1.0, deniedFull=1, clean=1, ga=0, reversals=0, moving=1.0)
        b = dict(a, laterOwn=2.0)
        good = dict(n=12, active=10, before=a, after=b, margin=1, reward=1)
        self.assertTrue(arcgrade.passes(stats, dict(first=good, second=good)))
        self.assertFalse(
            arcgrade.passes(stats, dict(first=good, second=dict(good, before=dict(a, moving=1.1))))
        )
        stats["curve"]["active"]["sharpPerTry"] = 0.5
        self.assertFalse(arcgrade.passes(stats, dict(first=good, second=good)))
