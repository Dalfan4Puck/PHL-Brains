"""Paired motion features, contact targets and pressure gates without game files."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from research.response.sight.touch import WINDOW, Pressure, Touch, describe, inputs, pressure
from research.response.sight.wrist import row
from research.response.sight.pressure import save_readings
from research.response.release import Aligned


def obs():
    o = np.zeros(152, "f")
    o[3:5] = [1, 3]
    o[10] = 1
    o[13:15] = [0, 1]
    o[15:22] = [0.43, 1.62, 1.67, 0.05, 0.2, 2.55, 0.4]
    o[24:30] = [0.34, 1.63, 0.07, 0.2, 2.4, 0.1]
    o[36] = 3.0
    o[40] = 1
    o[82:84] = [3.0, 4.0]
    o[88:90] = [0.81, 1.98]
    return o


def fake(path, width=29):
    dims = (width * WINDOW, 96, 64, 32, 6)
    w = dict(mu=np.zeros(width, "f"), scale=np.ones(width, "f"))
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        w[f"w{i}"] = np.zeros((a, b), "f")
        w[f"b{i}"] = np.zeros(b, "f")
        w[f"w{i}"][0, 0] = 1.0
    np.savez(path, **w)


class TestPressure(unittest.TestCase):
    def test_pose_matches_training_frame_for_each_hand(self):
        for h in (-1.0, 1.0):
            o = obs()
            o[10] = h
            prev = np.array([0.1, np.sqrt(0.99)])
            np.testing.assert_allclose(inputs(o, prev), row(o, 3.0, np.zeros(5))[:15])
            a = inputs(o, prev)
            o[40] = 0
            o[80:92] = 0
            np.testing.assert_equal(a, inputs(o, prev))

    def test_rotating_does_not_mean_a_puck_impulse(self):
        a = np.zeros(15)
        a[6] = 2.0
        b = a.copy()
        b[13] = 3.0
        b[6:8] = [2 * np.sqrt(0.99), 0.2]
        c = describe(b, a, 1.0)
        np.testing.assert_allclose(c[13:16], 0, atol=1e-6)
        b[6] += 3.2
        self.assertAlmostEqual(describe(b, a, 1.0)[13], 3.2, places=5)
        np.testing.assert_equal(describe(b, a, 0.0)[13:16], np.zeros(3))

    def test_velocity_and_missing_opponent(self):
        np.testing.assert_equal(pressure(np.array([99.0, 99.0, 99.0, 10.0])), np.zeros(4))
        self.assertGreater(pressure(np.array([0.5, 2.0, 2.0, 10.0]))[-1], 0.0)

    def test_window_is_causal_and_clears_between_legs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "touch2.npz"
            fake(p)
            with self.assertRaises(ValueError):
                Touch(p)
            sensor = Touch(p, True)
            o = obs()
            first = sensor.push(o)
            self.assertTrue(first[0] > 0.5)
            np.testing.assert_equal(sensor.history[1:], 0)
            previous = sensor.history[0].copy()
            o[15] -= 0.78
            next_read = sensor.push(o)
            self.assertLess(next_read[0], 0.5)
            np.testing.assert_equal(sensor.history[1], previous)
            self.assertGreater(first[0], 0.5)
            sensor.reset()
            np.testing.assert_equal(sensor.push(obs()), first)
            fake(p, 25)
            with self.assertRaises(ValueError):
                Touch(p, True)

    def test_private_gate_on_one_active_skater(self):
        agent = Pressure.__new__(Pressure)
        agent.readings = []
        views = np.stack([obs()] * 10)
        roles = np.zeros(10)
        roles[5] = 1.0

        class FakeRead:
            def push(self, view):
                return np.array([0.2, 0.0, 0.0, 0.0, 0.0, 1.0])

        agent.tactile = FakeRead()
        with patch.object(Aligned, "step", side_effect=lambda a, r: a):
            view = agent.step(views, roles)
            self.assertEqual(view[5, 40], 0)
            np.testing.assert_equal(views[:, 40], 1.0)
            np.testing.assert_equal(view[:5], views[:5])
            with self.assertRaises(ValueError):
                agent.step(views, np.zeros(10))
            with self.assertRaises(ValueError):
                agent.step(views, np.ones(10))
        with tempfile.TemporaryDirectory() as d:
            save_readings(Path(d), [agent], [5])
            with np.load(Path(d) / "senses.npz", allow_pickle=False) as z:
                self.assertEqual(z["q"].shape, (1, 1, 6))
                np.testing.assert_equal(z["slots"], [5])

    def test_shot_needs_both_custody_and_recent_control(self):
        a = Pressure.__new__(Pressure)
        o = obs()
        with patch.object(Aligned, "consider", return_value="ok") as action:
            for own, recent, near in [(0.4, 0.9, 1), (0.9, 0.2, 1), (0.99, 0.9, 0), (0.8, 0.7, 1)]:
                a.sense = [own, 0.0, recent, 0.0, 0.0, 0.0]
                o[40] = near
                result = a.consider(o, None)
                self.assertEqual(result, "ok" if near and own > 0.65 and recent > 0.6 else None)
            self.assertEqual(action.call_count, 1)
