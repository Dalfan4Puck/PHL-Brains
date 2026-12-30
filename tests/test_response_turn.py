"""Only synthetic skaters, no engine, releases or game data."""

import unittest

import numpy as np

from phl_brains.ctu import geometry
from research.response.course import keys
from research.response.sight.sync import Sync
from research.response.sight.turn import actions, camera, projected
from research.response.sight.turn_roll import chunks, scene
from research.teamplay import observe


def setup(side, hand):
    team = 5 * side
    b = np.zeros((10, 48), "f")
    me = b[team]
    me[0:2] = [1 - 2 * side, hand]
    me[4:7] = [13.8, 0.2, -36.0]
    me[7:11] = [0.0, 0.6, 0.0, 0.8]
    me[11:14] = [4.6, 0.0, 1.35]
    me[17] = 0.381
    me[19:22] = [1, 0, 0]
    me[22:25] = [14.0, 0.2, -35.0]
    me[25:29] = [0.0, 0.6, 0.0, 0.8]
    me[29:35] = [0.45, 0.8, 0.1, 0.5, 0.78, -0.42]
    me[36:38] = [-1.0, 1.0]
    roles = np.zeros(10, int)
    roles[team] = 1
    f = np.zeros(12, "f")
    f[4:10] = [15.6, 0.08, -34.9, 3.46, 0.05, -0.81]
    obs = observe(b, b, f[4:10], roles, side, 3, 350)[0][0]
    return me, f, obs, me[[36, 37, 19, 20, 21]].copy()


class TestSkating(unittest.TestCase):
    def test_same_inputs_for_training_and_play(self):
        for side in (0, 1):
            for h in (-1, 1):
                me, f, o, prev = setup(side, h)
                gt = scene(me, f, prev)
                self.assertEqual(gt[22], me[17])
                self.assertNotEqual(gt[22], gt[11])
                mat = np.repeat(gt[None], len(actions), axis=0)
                old = mat[:, 15:20].copy()
                mat[:, 15:20] = actions
                x = projected(mat, old)
                moves, y = camera(o, o[13:15], prev)
                self.assertEqual(y.shape, (len(actions), 93))
                np.testing.assert_allclose(y, x, atol=5e-5)
                np.testing.assert_array_equal(moves[:, 0], actions[:, 0] * h)
                np.testing.assert_array_equal(moves[:, 1:], actions[:, 1:])
                # Shifting stamina may change projected positions. The raw
                # state must not substitute it for the actual sideways speed.
                c = o.copy()
                c[5] = 0.95
                z = camera(c, c[13:15], prev)[1]
                np.testing.assert_array_equal(z[:, :22], y[:, :22])
                self.assertTrue(np.all(z[:, 22] > 0.94))
                with self.assertRaises(ValueError):
                    projected(np.zeros((15, 29)), old)

    def test_rotation_from_consecutive_positions(self):
        me, f, o, prev = setup(1, -1)
        now = geometry.body_axes(me)[1]
        earlier = np.array([0.94, np.sqrt(1 - 0.94**2)])
        delta = (now[0] * earlier[1] - now[1] * earlier[0]) * 30
        _, y = camera(o, [earlier[0], -earlier[1]], prev)
        np.testing.assert_allclose(y[:, 13], -delta, atol=2e-5)

    def test_no_hindsight(self):
        _, _, o, prev = setup(0, 1)
        a = camera(o, o[13:15], prev)[1]
        o[[0, 1, 39, 40, 41]] = 47
        o[44:] = 2.0
        b = camera(o, o[13:15], prev)[1]
        np.testing.assert_array_equal(a, b)
        o[24] += 0.3
        c = camera(o, o[13:15], prev)[1]
        self.assertGreater(np.max(abs(b - c)), 0.1)

    def test_unsupported_or_shooting_keeps_baseline(self):
        class Fake:
            def rank(self, *unused):
                scores = np.zeros(len(actions))
                scores[0] = 1.0
                return actions, scores, np.zeros_like(scores), None

        k = object.__new__(Sync)
        k.turn = Fake()
        k.used = 0
        _, _, o, prev = setup(0, 1)
        o[15:19] = [0.1, 1.7, 1.71, 0.07]
        o[29] = 0.23
        o[30:32] = [0.21, 14.0]
        for carrier, move, changed in [
            (False, [0, -1, 0, 0, 1], False),
            (True, [1, 1, 1, 0, 0], False),
            (False, [1, 1, 1, 0, 0], True),
        ]:
            idx = np.flatnonzero(np.all(keys == move, axis=1))[0]
            merit = np.zeros(len(keys))
            merit[idx] = 0.2
            k.refine(o, o[13:15], prev, carrier, merit)
            self.assertEqual(merit.argmax() != idx, changed)

    def test_chunks_cover_once(self):
        self.assertEqual([i for a, b in chunks(1660) for i in range(a, b)], list(range(1660)))
        with self.assertRaises(ValueError):
            list(chunks(2401))

    def test_neural_pose_and_wall_measurements_use_same_axes(self):
        from research.response.sight.wall import inputs, project

        for side in (0, 1):
            for hand in (-1, 1):
                me, f, o, prev = setup(side, hand)
                q = scene(me, f, prev)
                zeros = np.zeros((1, 1), "f")
                constant = lambda a: zeros + a
                v = project(
                    o, zeros, zeros, zeros, constant(1.0), *[constant(o[k]) for k in (3, 4, 15, 16, 19, 20)]
                )
                np.testing.assert_allclose(
                    v[0, 0, :8], np.r_[q[[0, 1, 11, 12]], q[6:8] + q[11:13], q[20:22]], atol=5e-6
                )
                self.assertAlmostEqual(v[0, 0, 8], geometry.board(me[None, [4, 6]])[0][0], places=4)
                self.assertAlmostEqual(min(v[0, 0, 8], 6.0), q[14], places=4)
                self.assertEqual(inputs(v[0]).shape, (1, 62))
                self.assertAlmostEqual(v[0, 0, 9], geometry.board(f[None, [4, 6]])[0][0], places=4)

    def test_no_four_second_projection_through_an_opponent_stick(self):
        from research.response.sight.race import Race

        r = object.__new__(Race)
        _, _, o, _ = setup(1, -1)
        o[[88, 136, 148]] = 40.0
        self.assertGreater(r.horizon(o), 20.0)
        for j in (88, 136, 148):
            busy = o.copy()
            busy[j] = 0.25
            self.assertEqual(r.horizon(busy), 7.3)

    def test_intercept_reverses_with_puck_velocity(self):
        from research.response.sight.race import race

        _, _, o, _ = setup(0, 1)
        o[11:22] = [0, 0, 0, 1, 0, 6.0, 6.0, 0.08, 6.0, 0.3, 0]
        t = np.full((1, 2), 0.53)
        x = np.array([[-1.2, 1.2]])
        z = np.full_like(t, 2.0)
        s = np.zeros_like(t)
        c = np.ones_like(t)
        margin = race(o, t, x, z, s, c, x, 2 * c, s, None)
        self.assertGreater(margin[1], margin[0])
        o[19] *= -1
        np.testing.assert_allclose(margin[::-1], race(o, t, x, z, s, c, x, 2 * c, s, None), atol=1e-5)

    def test_guard_disables_wall_utility_during_a_challenge(self):
        from unittest.mock import patch

        from research.response.sight.race import Guard

        _, _, o, prev = setup(0, 1)
        o[17] = 2.0
        o[18] = 0.07
        o[36] = 2.2
        o[[88, 136, 148]] = 10.0
        unit = object.__new__(Guard)
        unit.exits = object()
        a = np.ones((4, 12))
        with patch("research.response.sight.race.on_wall", return_value=np.ones(12)) as call:
            for i in (88, 136, 148):
                busy = o.copy()
                busy[i] = 0.32
                x = unit.approach(busy, False, np.ones(12), 0.5, (a,) * 8, (a,) * 4)
                np.testing.assert_allclose(x, 0.5)
            call.assert_not_called()
            x = unit.approach(o, False, np.ones(12), 0.5, (a,) * 8, (a,) * 4)
            call.assert_called_once()
            np.testing.assert_allclose(x, 1.5)
