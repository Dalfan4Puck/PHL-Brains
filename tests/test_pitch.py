"""Pitch control, measurement and teacher inputs on a real control grid."""

import io
import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy and PyTorch") from exc

from research.duel import danger, gesture, lowstick, pitch, rating
from research.mentor import student
from tests.test_duet import scene


class Pitch(unittest.TestCase):
    def test_emergency_keeps_the_approach_and_yaw(self):
        for hand in [1, -1]:
            o, belief, _, u, _ = scene(hand)
            belief[0, :3] = [0.01, 0.05, 0.94]
            u[0, 5:] = [hand, 16, 23 * hand]
            z = lowstick.Check(lambda *a: (5, 0.2))
            old = u.copy()
            result = []
            for k in range(7):
                order = u.copy()
                order[0, 6] = max(old[0, 6] - student.LIMIT[1], 16)
                now = z.act(o, belief, old, order)
                np.testing.assert_array_equal(
                    now[:, [0, 1, 2, 3, 4, 5, 7]], order[:, [0, 1, 2, 3, 4, 5, 7]]
                )
                self.assertLessEqual(abs(now[0, 6] - old[0, 6]), student.LIMIT[1])
                result.append(float(now[0, 6]))
                old = now
            self.assertEqual(result, [16, 16, 20.5, 25, 29.5, 34, 36])
            belief[0, :3] = [0.02, 0.97, 0.01]
            self.assertIs(z.act(o, belief, old, u), u)
            self.assertEqual(z.output, [0] * 4)

    def test_call_off_on_recovery_or_elevation(self):
        for reset in ["recovered", "air"]:
            o, belief, _, u, _ = scene()
            z = lowstick.Check(lambda *a: (6, 0.35))
            belief[0, :3] = [0.1, 0.1, 0.8]
            for t in range(3):
                z.act(o, belief, u, u)
            self.assertEqual(z.pending, pitch.LENGTH - 1)
            if reset == "recovered":
                belief[0, :3] = [0.07, 0.64, 0.29]
            else:
                o[0, 18] = 0.42
            self.assertIs(z.act(o, belief, u, u), u)
            self.assertEqual(z.pending, 0)
            self.assertFalse(z.output[-1])

    def test_legal_from_every_pitch_and_after_the_handoff(self):
        a = np.array([3, 16, -55], "f")
        u = np.zeros((1, 12, 2, 8), "f")
        u[0, :, 0, 5:8] = a
        u[0, :, 0, 6] = [5, -6, -17, -25, -25, -19, -11, -2, 3, 14, 18, 27]
        moves = pitch.alternatives(dict(keys=u, seat=[0], prior=a[None]), 0)
        np.testing.assert_array_equal(moves[0], u[0, :, 0, 5:])
        self.assertTrue((moves >= student.LO).all() and (moves <= student.HI).all())
        ext = np.concatenate([np.broadcast_to(a, (len(moves), 1, 3)), moves], axis=1)
        self.assertTrue((abs(np.diff(ext, axis=1)) <= student.LIMIT).all())

    def test_no_label_or_unused_observation(self):
        o, _, _, u, _ = scene()
        o[:, 10] = 1
        o[:, 26] = 0.24
        u[:, 6] = 20
        x, k = lowstick.features(o, u[:, 5:], u)
        self.assertEqual(k.shape[:2], (1, len(pitch.ANGLE)))
        self.assertTrue(np.isfinite(x).all() and np.isfinite(k).all())
        o[:, 92:] = 1e7
        y, extra = lowstick.features(o, u[:, 5:], u)
        np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(k, extra)

    def test_neutral_is_an_option_after_serialization(self):
        o, _, _, u, _ = scene()
        x, k = lowstick.features(o, u[:, 5:], u)
        y = np.zeros((8, 7, 3), "f")
        fit = rating.Lesson(
            torch.from_numpy(x.repeat(8, axis=0)),
            torch.from_numpy(k.repeat(8, axis=0)),
            torch.from_numpy(y),
            torch.arange(8),
            torch.ones(8, dtype=torch.bool),
            101,
        )
        fit.fit(1, 1)
        cfg = dict(count=1, threshold=99.0, penalty=0.5, config=fit.config)
        f = io.BytesIO()
        np.savez_compressed(f, **fit.pack("pitch"))
        f.seek(0)
        with np.load(f, allow_pickle=False) as d:
            choice = lowstick.read(d, cfg)
        self.assertEqual(choice(o, u[:, 5:], u)[0], 0)

    def test_clear_is_more_valuable_if_beaten(self):
        y = np.zeros((2, 7, len(gesture.FIELDS)), "f")
        y[:, 1, gesture.FIELDS.index("safeLoose")] = 1.0
        z = lowstick.targets(y, np.array([True, False]))
        np.testing.assert_array_equal(z[:, 0], 0)
        self.assertGreater(z[0, 1, 0], z[1, 1, 0])
        y[:, 1, gesture.FIELDS.index("threat")] = 1.0
        self.assertLess(lowstick.targets(y, np.array([True, False]))[0, 1, 0], z[0, 1, 0])


class Height(unittest.TestCase):
    def test_closest_point_is_not_automatically_a_touch(self):
        b = np.zeros((24, 10, 48), "f")
        b[:, 0, 28] = 1
        b[:, 0, 23] = 0.4
        b[:, 0, 24] = -1.328
        h = np.zeros((24, 10, 10), "f")
        owner = np.r_[np.full(9, 5), np.full(15, -1)]
        puck = np.zeros((24, 6), "f")
        first = danger.approach(owner, puck, b, h, 0)
        self.assertEqual(first["misses"], 1)
        self.assertEqual(first["lowPuckHighMiss"], 1)
        h[9, 0, :2] = [1, 0.012]
        last = danger.approach(owner, puck, b, h, 0)
        self.assertEqual(last["misses"], 0)
        self.assertEqual(last["highTouch"], 1)
