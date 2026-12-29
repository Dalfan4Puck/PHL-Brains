import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples import release
    from examples.release import motion


@unittest.skipUnless(np is not None, "NumPy for complete shot trials")
class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = release.load()
        cls.nets = release.weights()

    def test_split_and_ranges(self):
        split, obs, arms, labels, pose = self.data.values()
        self.assertEqual(int(split[:, 1].sum()), 105)
        self.assertEqual(len(np.unique(obs, axis=0)), 1152)
        self.assertEqual(set(obs[:, 10]), {-1, 1})
        self.assertTrue(np.all(labels[:, :, 1:5] <= labels[:, :, :4]))
        np.testing.assert_array_equal(obs[:, 157:], np.column_stack((pose[:, 47], pose[:, -2:])))
        prev = np.broadcast_to(obs[:, None, None, 157:], (len(obs), 24, 1, 3))
        changes = np.diff(np.concatenate((prev, arms), axis=2), axis=2)
        self.assertTrue(np.all(abs(changes) <= np.array([1, 14, 27]) + 1e-4))
        self.assertTrue(np.all(arms[..., 0] == np.rint(arms[..., 0])))
        self.assertTrue(np.all(arms >= [-4, -10, -92.5]))
        self.assertTrue(np.all(arms <= [4, 70, 92.5]))
        # The check group includes every proposed shot from each of its starts.
        for i in (0, 1):
            family = split[split[:, 0] == i]
            np.testing.assert_array_equal(family[:, 1], np.arange(len(family)) % 11 == 3)

    def test_sensor_only_scoring(self):
        check = self.data["split"][:, 1] == 1
        obs = self.data["obs"][check]
        arms = self.data["arms"][check]
        choices = release.choose(obs, arms, self.nets)
        labels = self.data["outcomes"][check]
        self.assertEqual(release.score(labels, np.zeros_like(choices))["on"], 8)
        result = release.score(labels, choices)
        self.assertEqual((result["on"], result["fast_on"], result["fast_placed"]), (49, 15, 11))
        np.testing.assert_array_equal(
            23 - choices[:6], release.choose(obs[:6], arms[:6, ::-1], self.nets)
        )
        for bad in (choices[:-1], choices.astype(float), choices + 24, choices - 24):
            with self.assertRaises(ValueError):
                release.score(labels, bad)

    def test_fresh_proposals(self):
        for i in (3, 14, 551, 616):
            obs = self.data["obs"][i]
            arms = motion.proposals(obs, 10)
            self.assertEqual(arms.shape, (20, 13, 3))
            pick = 0 if self.data["split"][i, 0] else 10
            np.testing.assert_allclose(arms[pick], self.data["arms"][i, 0], atol=5e-4)
            for quick in (False, True):
                ranks = motion.rank(obs, arms, self.nets, quick)
                self.assertTrue(np.all(np.isfinite(ranks)))
                np.testing.assert_allclose(ranks[::-1], motion.rank(obs, arms[::-1], self.nets, quick),
                                           rtol=1e-5, atol=1e-5)

    def test_integrity_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("shots.npz", "weights.npz"):
                (Path(tmp) / name).write_bytes(b"not data")
            with mock.patch.object(release, "ROOT", Path(tmp)):
                for read in (release.load, release.weights):
                    with self.assertRaisesRegex(ValueError, "Restore"):
                        read()

    def test_misses(self):
        result = release.measure(np.zeros((3, 13)))
        self.assertEqual(result["starts"], 3)
        self.assertEqual(result["on"], 0)
        self.assertIsNone(result["mps_on"])
        self.assertIsNone(result["contact_ms_on"])
