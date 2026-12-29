import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples import handoff, release
    from examples.release import moving, skater
    from phl_brains.ctu.cli import entry
    from phl_brains.sensors import FIELDS


@unittest.skipUnless(np is not None, "NumPy for moving releases")
class MovingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = moving.data()
        cls.obs = release.load()["obs"]
        cls.nets = moving.weights()

    def test_inputs_and_splits(self):
        d = self.data
        train = d["game"] < 85
        self.assertEqual((train.sum(), (~train).sum()), (2037, 487))
        self.assertEqual(set(d["game"]), set(range(59, 90)))
        self.assertEqual(np.bincount(d["source"]).tolist(), [0, 1244, 1280])
        self.assertTrue(np.all(d["outcomes"][..., 1:5] <= d["outcomes"][..., :4]))
        prev = np.broadcast_to(d["obs"][:, None, None, 157:], (len(train), 22, 1, 3))
        delta = np.diff(np.concatenate((prev, d["arms"]), axis=2), axis=2)
        self.assertTrue(np.all(np.abs(delta) < np.array([1, 14, 27]) + 1e-4))
        # An unused opponent slot contains only the empty-slot observations.
        self.assertEqual(set(np.unique(d["obs"][:, 44:152])), {0.0, 120.0})
        with self.assertRaises(ValueError):
            moving.weights("unknown")

    def test_pose_requires_the_correct_face(self):
        x = dict(zip(FIELDS, map(float, self.obs[58])))
        self.assertTrue(moving.offer(x))
        for key, value in (("stick.gap", 0.66), ("goal.distance", 22), ("puck.height", 0.29),
                           ("fallen", 1), ("close_control", 0)):
            self.assertFalse(moving.offer({**x, key: value}))
        self.assertFalse(moving.offer({**x, "stick.right": x["puck.right"], "stick.ahead": x["puck.ahead"]}))
        for key in ("hand", "puck.right", "stick.right", "goal.right"):
            x[key] *= -1
        self.assertTrue(moving.offer(x))

    def test_same_hand_and_moving_coordinates(self):
        row = self.obs[58].astype(float)
        x = dict(zip(FIELDS, map(float, row)))
        pick = moving.choose(x, row[13:15], row[-3:], self.nets)
        self.assertTrue(pick.accepted)
        self.assertAlmostEqual(pick.on, 0.776, delta=0.002)
        self.assertAlmostEqual(pick.speed, 33.19, delta=0.03)
        self.assertTrue(np.all(np.abs(np.diff(np.vstack((row[-3:], pick.swing)), axis=0))
                               <= np.array([1, 14, 27]) + 1e-4))
        # The previous wrist, not a proposal from the underlying policy, is the origin.
        x["base.yaw"] = 90
        x["base.pitch"] = 0
        self.assertEqual(moving.choose(x, row[13:15], row[-3:], self.nets).index, pick.index)
        with self.assertRaises(ValueError):
            moving.choose(x, row[13:15], [0, 0, np.nan], self.nets)

    def test_replay_both_sources(self):
        for version, expected in (("film", [(135, 51, 98), (56, 16, 27)]),
                                  ("mixed", [(138, 41, 99), (59, 21, 32)])):
            src, idx, rows = moving.replay(version)
            self.assertTrue(np.all((idx >= 0) & (idx < 22)))
            for i, stats in enumerate(expected, 1):
                r = release.measure(rows[src == i])
                self.assertEqual((r["on"], r["placed"], r["fast_on"]), stats)

    def test_handoff_and_rest(self):
        row = self.obs[58].astype(float)
        x = dict(zip(FIELDS, map(float, row)))
        player = skater.Skater(entry(str(release.ROOT.parent / "cradle.brain.json")))
        initial = (*row[13:15], 9.0, row[158], row[159], 0.0, 0.0, row[157])
        state = handoff.ZERO * 2 + tuple(map(float, initial)) + skater.EMPTY
        x["time"] = 2
        wrist = row[-3:]
        for i in range(19):
            r = player.step(x, state)
            self.assertEqual(skater.SHOT in r.fired, i < 14)
            self.assertEqual(len(r.memory), len(state))
            u = np.array([r.controls[k] for k in skater.AXES])
            self.assertTrue(np.all(abs(u - wrist) <= skater.STEP + 1e-4))
            state, wrist = r.memory, u
        self.assertEqual(state[21], 0)
        self.assertEqual(state[24:], skater.EMPTY)
        with self.assertRaises(ValueError):
            player.step(x, (0.0,) * 17)
