"""The backswing study changes one distance. Only training releases label the opportunities."""

import importlib.util
import math
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs NumPy")
class WindupTest(unittest.TestCase):
    def observation(self, gap):
        return {
            "goal.right": -7.0,
            "goal.ahead": 13.0,
            "goal.distance": math.hypot(7.0, 13.0),
            "puck.right": 0.9,
            "puck.ahead": 1.5,
            "puck.height": 0.08,
            "puck.vr": 0.0,
            "puck.vf": 6.0,
            "vr": 0.0,
            "vf": 6.0,
            "stick.right": 0.9 + gap,
            "stick.ahead": 1.5,
            "stick.gap": gap,
            "attack_right": 0.0,
            "attack_ahead": 1.0,
            "hand": 1.0,
            "close_control": gap < 0.88,
            "fallen": 0.0,
        }

    def test_range_and_slip(self):
        from research.windup.run import compare

        self.assertEqual(compare(self.observation(0.49)), (True, True))
        self.assertEqual(compare(self.observation(0.72)), (False, True))
        self.assertEqual(compare(self.observation(0.95)), (False, True))
        self.assertEqual(compare(self.observation(1.10)), (False, False))
        x = self.observation(0.95)
        for field, value in (
            ("puck.vf", 14),
            ("stick.right", 0.1),
            ("puck.height", 0.27),
            ("fallen", 1),
            ("goal.ahead", 0.5),
            ("goal.distance", 24),
        ):
            with self.subTest(field=field):
                self.assertEqual(compare({**x, field: value}), (False, False))

    def test_release_is_unique(self):
        import numpy as np
        from research.windup.run import releases

        p = np.zeros((18, 6))
        p[:, 2] = 23
        p[12:, 5] = 33
        b = np.zeros((18, 10, 29))
        gap = np.full((18, 10), 3.0)
        self.assertEqual(releases(p, b, gap)[0], {})
        b[12, 0, 23] = 1
        gap[12, 0] = 0.26
        self.assertEqual(releases(p, b, gap)[0], {0: [12]})
        b[11, 7, 23] = 1
        gap[11, 7] = 0.32
        self.assertEqual(releases(p, b, gap)[0], {})

    def test_count_releases_and_other_frames_separately(self):
        import numpy as np
        from research.windup.run import tally

        offer = np.zeros((38, 2), bool)
        offer[[2, 9, 18, 22]] = True
        offer[[6, 7, 15, 16, 33], 1] = True
        speed = np.zeros(len(offer))
        speed[14] = 33
        speed[26] = 28
        # The first event gains earlier frames. The second sees both at its boundaries.
        np.testing.assert_array_equal(tally(offer, [14, 26], speed), [2, 2, 2, 1, 1, 1, 1, 3, 4, 9, 1])

    def test_no_future_screen(self):
        import numpy as np
        from research.windup.run import screens

        p = np.zeros((12, 6), dtype="f")
        v = np.zeros((12, 29), dtype="f")
        v[:, 0:2] = (7.0, 27.26)
        v[:, 4:6] = (0, 1)
        p[:, 0:3] = (7.9, 0.08, 28.76)
        v[:, 7:10] = (8.85, 0.08, 28.76)
        gap = np.linalg.norm(v[:, 7:10] - p[:, :3], axis=1)
        before = screens(p, v, 1, 1, gap)
        self.assertTrue(before[:, 1].all())
        p[5:] = 0.0
        v[5:] = 0.0
        after = screens(p, v, 1, 1, np.linalg.norm(v[:, 7:10] - p[:, :3], axis=1))
        np.testing.assert_array_equal(before[:5], after[:5])
        self.assertFalse(after[5:].any())
