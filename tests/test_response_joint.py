"""Small deterministic checks around the transfer and pass experiment."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("numpy") and find_spec("torch"), "Uses match packages")
class JointTests(unittest.TestCase):
    def test_same_puck_opposite_face(self):
        import numpy as np

        from research.response.around import flank

        o = np.zeros(152, "f")
        o[10] = 1.0
        o[15:17] = [-0.5, 1.8]
        o[24:26] = [-0.8, 1.8]
        side = flank(o)
        self.assertLess(side, 0)
        o[24] = -0.2
        self.assertAlmostEqual(flank(o), -side, places=5)
        o[[10, 15, 24]] *= -1.0
        self.assertAlmostEqual(flank(o), -side, places=5)

    def test_motion_respects_wrist_and_roll_limits(self):
        import numpy as np

        from research.response.around import moves
        from research.response.rotating import features

        n = 160
        o = np.zeros(152, "f")
        o[10] = o[14] = 1.0
        o[4] = 6.6
        o[15:21] = [0.5, 2.2, 2.26, 0.08, -3.2, 4.0]
        o[24:27] = [0.84, 1.9, 0.08]
        prev = np.array([0.0, 41.0, 37.0], "f")
        path = moves(o, prev, 1.6, n, np.random.default_rng(11))
        self.assertEqual(path.shape, (n, 9, 3))
        start = np.broadcast_to(prev, (n, 1, 3))
        self.assertTrue(
            (np.max(abs(np.diff(path, axis=1, prepend=start)), axis=(0, 1)) <= [1.001, 9.501, 16.801]).all()
        )
        self.assertTrue(np.array_equal(path[:, :, 0], np.rint(path[:, :, 0])))
        inputs = features(np.broadcast_to(o, (n, len(o))), start[:, 0], np.zeros((n, 5), "f"), path, 1.6)
        self.assertEqual(inputs.shape, (n, 267))
        self.assertTrue(np.isfinite(inputs).all())

    def test_first_change_counts_frame_zero(self):
        import numpy as np

        from research.response.receive import first_other

        a = np.zeros((90, 10, 12), "f")
        b = a.copy()
        b[0, 0, 6] = 0.7
        b[3, 0, 0] = 1.0
        self.assertEqual(first_other(b, a, slice(0, 5)), 3)
        self.assertEqual(first_other(b, a, slice(5, 8)), 0)
        self.assertIsNone(first_other(a, a, slice(5, 8)))

    def test_change_needs_held_puck_and_blade_travel(self):
        import numpy as np

        from research.response.compare import face_change

        a = np.arange(101)
        fore = a == 2
        back = a == 42
        lateral = np.where(a > 20, 1.0, 0.0)
        self.assertTrue(face_change(fore, back, lateral, lateral, 0, len(a)))
        self.assertFalse(face_change(fore, back, lateral, lateral * 0.3, 0, len(a)))
        self.assertFalse(face_change(fore, back, lateral * 0.3, lateral, 0, len(a)))
        self.assertFalse(face_change(fore, back, lateral, lateral, 0, 48))

    def test_early_goal_matches_full_shift_only_at_same_seed(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from research.response.compare import match_key

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            q = dict(initial="opening", roles=[1] + [0] * 9, goal=-1)
            f = folder / "response.json"

            def write(ticks, seed):
                f.write_text(
                    json.dumps(dict(ticks=ticks, seconds=12, seed=seed, style="teacher")), encoding="utf8"
                )

            write(543, 21)
            early = match_key(folder, q, 0, 543)
            q["goal"] = 0
            with self.assertRaises(ValueError):
                match_key(folder, q, 0, 543)
            write(1200, 21)
            self.assertEqual(early, match_key(folder, q, 0, 1200))
            write(1200, 22)
            self.assertNotEqual(early, match_key(folder, q, 0, 1200))
