"""Tests of bounded paths, measured follow-through and the control condition."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Uses match packages")
class ReleaseTests(unittest.TestCase):
    def test_strokes_with_both_grips(self):
        import numpy as np

        from research.response.release_model import features, measured
        from research.response.strokes import tracks

        n = 32
        for hand in [-1.0, 1.0]:
            o = np.zeros(152, "f")
            o[10] = hand
            o[14] = 1.0
            o[15:21] = (0.35, 1.9, 1.93, 0.08, 2.0, 4.0)
            o[24:27] = (0.13, 1.9, 0.04)
            prev = np.array([1.0, 41.0, 17.0], "f")
            plan = tracks(o, prev, 1.4, n, np.random.default_rng(123))
            self.assertEqual(plan.shape, (n, 12, 3))
            self.assertTrue(
                (
                    np.abs(np.diff(plan, axis=1, prepend=np.broadcast_to(prev, (n, 1, 3))))
                    <= [1.0, 14.0, 27.0]
                ).all()
            )
            self.assertTrue((plan[:, :, 0] == np.rint(plan[:, :, 0])).all())
            inputs = np.tile(o, (n, 1)), np.tile(prev, (n, 1)), np.zeros((n, 5)), plan, 1.4
            encoded = features(*inputs)
            self.assertEqual(encoded.shape, (n, 281))
            self.assertTrue(np.isfinite(encoded).all())
            flow = np.zeros((n, 6), "f")
            early = measured(*inputs, np.full(n, 2), flow, flow)
            flow[:, 0] = 4.0
            late = measured(*inputs, np.full(n, 2), flow, np.zeros_like(flow))
            self.assertEqual(late.shape, (n, 159))
            self.assertTrue(np.isfinite(late).all())
            self.assertGreater(np.max(abs(late - early)), 0.0)

    def test_projected_bounce(self):
        import numpy as np

        from research.response.edge import disk, features

        o = np.zeros(152, "f")
        o[14] = o[10] = 1.0
        o[11] = 20.0
        o[15] = 1.0
        o[18] = 0.074
        o[19] = 7.0
        t = np.array([0.05, 0.40])
        px, pz, vx, vz, height, up = disk(o, t)
        self.assertLess(px[-1] + o[11], 22.5)
        self.assertGreater(vx[0], 0.0)
        self.assertLess(vx[-1], 0.0)
        self.assertTrue((height >= 0.074).all())
        state = features(px, pz, vx, vz, t, t, t, height, up)
        self.assertEqual(state.shape, (2, 73))
        self.assertTrue(np.isfinite(state).all())

    def test_frozen_control_bypasses_reaim_only(self):
        import numpy as np

        from research.response.release import Aligned

        bot = Aligned.__new__(Aligned)
        bot.feedback = False
        o = np.zeros(152, "f")
        o[14] = o[10] = 1.0
        o[18] = 0.074
        o[20] = o[22] = 10.0
        bot.position = (o, None)
        bot.last = np.zeros(6, "f")
        bot.plan = np.zeros((12, 3), "f")
        self.assertTrue(bot.finish(o, 2))
        self.assertFalse(bot.plan.any())
        o[29] = 1.0
        self.assertFalse(bot.finish(o, 3))

    def test_extra_suite_is_disjoint(self):
        from research.response.__main__ import extra, loose, rushes

        ids = [s.id for s in extra()]
        self.assertEqual(len(set(ids)), 14)
        self.assertFalse(set(ids).intersection(s.id for s in loose() + rushes()))
        self.assertEqual(ids[8], "1v1-G078-1410")
        self.assertEqual(ids[13], "1v1-G072-12048")
