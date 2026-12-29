"""Offline checks of a 30 Hz wrist and its 100 Hz labels."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.drive import ROOT, weights, check, choose, features
    from examples.drive.player import Drive
    from examples.pulse import approach
    from examples.release.skater import STEP
    from phl_brains import FIELDS
    from phl_brains.ctu import cli


@unittest.skipIf(np is None, "Requires NumPy")
class DriveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = approach.data()
        cls.d = check.data()
        cls.model = check.practice()

    def test_held_approaches(self):
        self.assertEqual(set(self.p["game"]), set(range(85, 90)))
        o = self.d["obs"][self.d["offset"][:-1]]
        initial = self.p["bot"][:, 1, 0]
        np.testing.assert_allclose(o[:, [24, 25, 26, 15, 16, 18, 2]], initial[:, :7], atol=1e-5)
        np.testing.assert_allclose(np.hypot(o[:, 21], o[:, 22]), initial[:, 7], atol=1e-5)
        self.assertTrue(np.all(np.diff(self.d["offset"]) <= 33))
        self.assertFalse(self.d["obs"].flags.writeable)
        self.assertEqual(
            approach.summary(self.d["result"], self.d["start"][:, None]),
            dict(starts=317, on=154, placed=65, hard=107, hard_placed=45, quick_hard=94, speed_on=33.94),
        )

    def test_replay_and_reset(self):
        for i in (0, 3, 235, 0):
            start, end = self.d["offset"][i : i + 2]
            commands, first = check.replay(self.model, self.d, self.p["previous"], i)
            self.assertEqual(first, self.d["start"][i])
            np.testing.assert_allclose(commands, self.d["commands"][start:end], rtol=0, atol=0.0002)

    def test_rates(self):
        d = self.d
        for i, k in enumerate(d["start"]):
            a, b = d["offset"][i : i + 2]
            arm = d["commands"][a:b]
            delta = np.diff(np.vstack([d["obs"][a, 157:], arm]), axis=0)
            step = np.arange(len(delta)) - k
            shot = (k >= 0) & (step >= 0) & (step < 14)
            limits = np.where(shot[:, None], STEP, [1.0, 11.5, 17.0])
            self.assertTrue((abs(delta) <= limits + 1.0e-4).all())
            self.assertTrue((abs(arm[:, 0]) <= 4).all())

    def test_current_pose_only(self):
        p = self.d["obs"][0:1].astype("f")
        actions = choose.offer(p[0])[None]
        self.assertEqual(actions.shape, (1, 1280, 13, 3))
        x = features.features(p, actions[:, :16], np.array([0.0], "f"))
        self.assertEqual(x.shape, (1, 16, 388))
        pred = choose.predict(self.model.strike, x)
        self.assertEqual(pred.shape, (6, 1, 16, 32))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue(((pred[..., :24] >= 0) & (pred[..., :24] <= 1)).all())
        self.assertTrue((abs(np.diff(actions, axis=2)) <= STEP + 0.0001).all())

    def test_two_coaches(self):
        coach = cli.entry(ROOT / "inside.brain.json")
        live = Drive(coach)
        self.assertNotEqual(live.digest, self.model.digest)
        self.assertNotEqual(live.digest, Drive(coach, drill=True).digest)
        self.assertEqual(coach.digest, "d220d939c1cc97c26b842785232849435cace15dc446f93bcc71461901caac9c")
        with self.assertRaises(ValueError):
            live.step(dict.fromkeys(FIELDS, 0.0), (0.0,))
        with self.assertRaises(KeyError):
            weights("unknown")
