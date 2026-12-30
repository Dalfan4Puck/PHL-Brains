"""No rink needed. Check the human prior, interval boundaries and resets."""

import unittest
import tempfile
from pathlib import Path

import numpy as np
from research.response.sight.carry import Follow, Intent, compare
from research.response.sight.pace import eye, axes


def state():
    o = np.zeros(152, "f")
    o[2:6] = [5.1, 1.0, 5.0, 0.7]
    o[10] = 1
    o[15:22] = [0.3, 1.54, 1.6, 0.052, 0.25, 4.3, 0.2]
    o[24:30] = [0.48, 1.61, 0.058, 1.3, 4.2, 0.25]
    o[30:33] = [16.0, -8.0, 17.89]
    o[36:40] = [6.0, -0.8, 0.6, 2.2]
    o[80:88] = [3.0, 2.3, 3.8, 6.0, 3.0, 2.0, 1.2, 2.2]
    o[128:130] = [15.6, -7.1]
    return o


class Carry(unittest.TestCase):
    def test_extended_report_cannot_drop_a_seat(self):
        from research.response.sight.turn_report import read

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "focus").mkdir()
            with self.assertRaisesRegex(ValueError, "No matching runs"):
                read(root, focus_only=True)
            (root / "other").mkdir()
            with self.assertRaisesRegex(ValueError, "single-seat"):
                read(root, focus_only=True)

    def test_left_and_right_use_the_same_hand_frame(self):
        o = state()
        x = eye(o, 0.55)
        self.assertEqual(x.shape, (1, 75))
        o[[3, 10, 15, 19, 24, 27, 30, 37, 80, 84, 86, 128]] *= -1.0
        np.testing.assert_allclose(eye(o, -0.55), x)
        a = eye(o, -0.55)
        o[0:2] = [120, 80]
        o[40] = 1.0
        o[64] = 90.0
        np.testing.assert_equal(eye(o, -0.55), a)
        o[15] += 0.3
        self.assertGreater(np.linalg.norm(eye(o, -0.55) - a), 0.2)

    def test_human_frame_for_turning_left_hander(self):
        front = np.array([[0.6, 0.8], [-0.8, 0.6]])
        v = np.array([[0.8, -0.6], [1.0, 0.0]])
        np.testing.assert_allclose(
            axes(front, np.array([-1.0, 1.0]), v), [[-1.0, 0.0], [0.6, -0.8]], atol=1e-7
        )

    def test_released_puck_loses_the_carry(self):
        agent = Follow.__new__(Follow)
        agent.clear_carry()
        o = state()
        agent.reading = np.array([0.97, 0.7, 0.96, 0.9, 0.1, 0.0])
        for _ in range(15):
            agent.observe_control(o)
        self.assertLess(agent.age, agent.delay)
        agent.observe_control(o)
        self.assertEqual(agent.age, agent.delay)
        agent.reading = np.zeros(6)
        for _ in range(3):
            agent.observe_control(o)
        self.assertEqual(agent.age, 0)
        agent.reading = np.ones(6)
        agent.observe_control(o)
        self.assertEqual(agent.age, 0)
        agent.clear_carry()
        np.testing.assert_equal(agent.reading, np.zeros(6))
        self.assertEqual(agent.track, [])

    def test_safety_and_pickup_gates_do_not_change_the_base_score(self):
        a = Follow.__new__(Follow)
        a.clear_carry()
        a.exits = None
        o = state()
        o[88] = 0.4
        no_model = (np.ones((4, 4)),) * 8
        merit = np.arange(4.0)
        risk = np.ones(4) * 0.44
        for age, carrier in [(0, True), (18, False), (18, True)]:
            a.age = age
            np.testing.assert_allclose(
                a.approach(o, carrier, merit, risk, no_model, no_model[:4]), merit - risk
            )

    def test_turn_prediction_prefers_matching_skate_path(self):
        def prior(o, w):
            y = np.zeros((15, 4, 7))
            y[:, :, 0] = 0.35
            return np.full(15, 1 / 15), y, np.zeros(15)

        o = state()
        o[3:5] = 0
        a = np.tile([-0.35, 0.35], (4, 1))
        z = a * 0
        path = (z, z, z, np.sin(a), np.cos(a), z, z, z)
        fit = compare(o, path, prior, 0.0)
        self.assertEqual(fit[1], 0)
        self.assertLess(fit[0], -0.1)

    def test_shape_and_digest(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "pace1.npz"
            sizes = (75, 160, 144, 128, 450)
            params = {"mu": np.zeros(75, "f"), "sd": np.ones(75, "f"), "scale": np.ones(28, "f")}
            for j, (a, b) in enumerate(zip(sizes, sizes[1:])):
                params[f"w{j}"] = np.zeros((2, a, b), "f")
                params[f"b{j}"] = np.zeros((2, b), "f")
            np.savez(f, **params)
            with self.assertRaises(ValueError):
                Intent(f)
            net = Intent(f, refit=True)
            p, track, shot = net(state(), 0.5)
            self.assertEqual(track.shape, (15, 4, 7))
            np.testing.assert_allclose(p.sum(), 1.0)
            np.testing.assert_allclose(shot, 0.5)
            params["sd"][4] = 0.0
            np.savez(f, **params)
            with self.assertRaises(ValueError):
                Intent(f, refit=True)
