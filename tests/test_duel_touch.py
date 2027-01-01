"""Wrist comparison examples from controlled synthetic states."""

import unittest
import numpy as np

from research.duel import touch, deflect as d


class Clips(unittest.TestCase):
    def fixtures(self):
        n = 4
        q = dict(
            indices=np.arange(n),
            raw=np.zeros((n, 92), "f"),
            seat=np.array([0, 1, 1, 0]),
            route=np.full((n, 2), 2),
            prior=np.zeros((n, 3), "f"),
            who=np.full(n, 2),
            disk=np.zeros((n, 13), "f"),
            keys=np.zeros((n, 12, 2, 8), "f"),
        )
        q["raw"][:, 10] = [1, -1, 1, 1]
        rig = np.zeros((n, 10, 35), "f")
        rig[:, :, 28] = 1
        rig[:, 0, 22] = 1.5
        rig[:, 5, 22] = -1
        y = np.zeros((n, d.N + 1, len(d.FIELDS)), "f")
        y[:, :, d.FIELDS.index("last")] = 40
        y[:, [0, -1], d.FIELDS.index("lateTheirs")] = 0.8
        for key, val in (("own", 0.55), ("exact", 1), ("lateOwn", 0.9), ("ownHit", 1)):
            y[:, 2, d.FIELDS.index(key)] = val
        return q, y, rig

    def test_compare_world_gap_and_seat(self):
        q, y, rig = self.fixtures()
        z = d.points(y)
        z[1, 2, -1, :3] = [0.15, 0.24, -0.07]
        z[1, 2, -1, 6:9] = [0.15, -0.04, 0.14]
        example = touch.example(q, y, rig, 1, 2, "test")
        self.assertEqual(example["timeline"][0][2][-1], [-150, 70])
        self.assertEqual(example["timeline"][1][2][0][0], 1000)
        self.assertEqual(example["timeline"][2][2][0][0], -1500)
        self.assertEqual(example["gap"][2][-1], 35)
        self.assertEqual(example["wrist"][-1], example["wrist"][0])
        self.assertEqual(example["stats"][2], [22, 0, 1, 0, 9, 0])
        self.assertEqual(len(example["timeline"][1]), d.N + 1)
        y[1, 1, d.FIELDS.index("last")] = 33
        with self.assertRaisesRegex(ValueError, "Short shift"):
            touch.example(q, y, rig, 1, 2, "test")

    def test_require_repeat_and_real_height(self):
        q, y, _ = self.fixtures()
        z = d.points(y)
        z[0, -1, -1, 0] = 0.4
        z[1, 2, -1, 7] = 0.5
        y[2, 1, d.FIELDS.index("ended")] = 1
        self.assertEqual(list(touch.select(q, y))[0], ("Steal and hold", 3, 2))
        q["route"][3, 0] = 14
        with self.assertRaisesRegex(ValueError, "Training examples only"):
            list(touch.select(q, y))

    def test_separation_is_sideways_not_vertical(self):
        q, y, _ = self.fixtures()
        z = d.points(y)
        # First candidate goes higher. Second travels farther on the ice.
        y[1, 3, d.FIELDS.index("ownHit")] = 1
        z[1, 2, 3, :3] = [0.4, 0.8, 0]
        z[1, 3, 3, :3] = [0.1, 0, 0.55]
        selected = list(touch.select(q, y))
        self.assertEqual(selected[-1], ("A longer deflection", 1, 3))
        self.assertEqual(len({i for _, i, _ in selected}), len(selected))
