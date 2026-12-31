"""Every contest must stay playable from a single delayed observation."""

from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Need NumPy and PyTorch") from exc

from research.duel import (
    duet,
    counterplay,
    clearance,
    danger,
    safety,
    outletplay,
    rating,
    melee,
    relocate,
)
from research.mentor import student
from phl_brains.ctu import geometry as g
from research.teamplay import checked


def scene(hand=1):
    o = np.zeros((1, 152), "f")
    o[0, [10, 14, 16, 17, 25, 29, 34, 35, 82]] = [hand, 1, 1.4, 1.4, 1, 0.4, -4, 4, 2]
    p = np.zeros((1, 21), "f")
    p[0, :3] = [0.04, 0.9, 0.06]
    x = np.zeros((1, 141), "f")
    u = np.zeros((1, 8), "f")
    blade = SimpleNamespace(blade=np.array([[0.88, 0.3, 0.6, -0.2]], "f"))
    return o, p, x, u, blade


class Hands(unittest.TestCase):
    def test_mutual_opportunity_is_not_a_live_input(self):
        o, p, x, u, b = scene()
        m = duet.Contest()
        for _ in range(3):
            z = m.act(o, p, x, u, u, b)
            np.testing.assert_array_equal(z, u)
        self.assertEqual(m.obs[0], 1)
        state, choices = counterplay.features(m.obs[1][None], np.array([1]))
        self.assertEqual(choices.shape[:2], (1, len(duet.ACTIONS)))
        self.assertTrue(np.isfinite(state).all())
        p[0, :3] = [0.03, 0.04, 0.93]
        self.assertEqual(duet.readiness(o, p, b.blade), 2)
        p[0, :3] = [0.85, 0.10, 0.05]
        self.assertFalse(duet.readiness(o, p, b.blade))
        p[0, :3] = [0.03, 0.04, 0.93]
        o[0, 29] = 3
        self.assertFalse(duet.readiness(o, p, b.blade))

    def test_reverse_hands_and_immediate_abort(self):
        for h in (-1, 1):
            o, p, x, u, b = scene(h)
            m = duet.Contest(lambda role, v: (6, 0.4))
            for _ in range(3):
                out = m.act(o, p, x, u, u, b)
            self.assertEqual(out[0, 0], h)
            self.assertAlmostEqual(out[0, 7], 7 * h, places=5)
            p[0, :3] = [0, 0.02, 0.98]
            np.testing.assert_array_equal(m.act(o, p, x, out, u, b), u)
            self.assertEqual(m.count, 1)

    def test_no_counter_when_a_move_is_declined(self):
        o, p, x, u, b = scene()
        u[:] = [-1, 1, 1, 0, 0, -2, 30, -12]
        m = duet.Contest(lambda role, v: (0, 0.0))
        for _ in range(12):
            self.assertIs(u, m.act(o, p, x, u, u, b))
            self.assertEqual(m.count, 0)

    def test_single_move_and_foot_controls_respect_limits(self):
        for h in (-1, 1):
            for j in range(len(duet.ACTIONS)):
                o, p, x, u, b = scene(h)
                m = duet.Contest(lambda role, v: (j, 0.6))
                u[0, 7] = h * 89
                for _ in range(17):
                    out = m.act(o, p, x, u, u, b)
                    self.assertTrue((abs(out[:, 5:] - u[:, 5:]) <= student.LIMIT + 1e-5).all())
                    checked(np.pad(out, ((0, 3), (0, 0))), np.array([1, 0, 0, 0]))
                    u = out
                self.assertLessEqual(m.count, 6)


class Credit(unittest.TestCase):
    def test_orient_the_same_cell_for_both_players(self):
        n = melee.N
        y = np.zeros((1, n * n + 1, 2, len(counterplay.OUT)), "f")
        y[..., counterplay.OUT.index("clock")] = 100
        y[0, 2 * n + 3, :, 7:9] = [[0.7, 0.1], [0.1, 0.7]]
        z, u = counterplay.targets(y)
        self.assertAlmostEqual(u[0, 0, 2, 3, 1], 0.6, places=6)
        self.assertAlmostEqual(u[0, 1, 3, 2, 1], -0.6, places=6)
        np.testing.assert_allclose(u[:, :, 0], 0)
        self.assertAlmostEqual(z[0, 1, 3, 2, 7], 0.1)
        train = counterplay.against(torch.from_numpy(u), torch.tensor([[2, 3]]))
        self.assertLess(train[0, 1, 3, 1].item(), -0.28)
        self.assertGreater(train[0, 0, 2, 1].item(), 0.28)

    def test_value_is_against_same_reply(self):
        n = melee.N
        y = np.zeros((1, n * n + 1, 2, len(counterplay.OUT)), "f")
        y[..., 22] = 100
        y[0, 3::n, 0, 7] = 0.68
        y[0, 3::n, 1, 8] = 0.68
        y[:, -1] = y[:, 0]
        _, u = counterplay.targets(y)
        np.testing.assert_allclose(u[0, 0, :, 3], 0)

    def test_no_promotion_when_recoveries_fall(self):
        z = {"a": dict(changed=4, margin=0.5, goal=0, clean=-1)}
        self.assertFalse(counterplay.eligible("defender", z))
        self.assertTrue(counterplay.eligible("carrier", z))
        z["a"]["goal"] = -1
        self.assertFalse(counterplay.eligible("carrier", z))

    def test_subthreshold_and_uncertain_values(self):
        pred = torch.zeros((3, 2, 3, 1))
        pred[:, 0, 2, 0] = torch.tensor([-1.0, 0.2, 1.1])
        pred[:, 0, 1, 0] = 0.05
        pred[:, 1, 1, 0] = 0.15
        self.assertEqual(rating.choices(pred, 0.08, 0.7)[0].tolist(), [0, 1])

    def test_detect_prelude_drift_without_scoring_a_win(self):
        a = np.zeros((3, 630), "f")
        b = a.copy()
        self.assertTrue(melee.aligned(a, b))
        b[1, 4] = 0.005
        self.assertFalse(melee.aligned(a, b))
        b = a.copy()
        b[1, 19 + 56] = 1
        self.assertFalse(melee.aligned(a, b))

    def test_played_away_from_our_net_counts_separately(self):
        event = dict(tick=30, held=False, separated=True, beaten=True)
        owner = np.full(130, -1)
        owner[:30] = 5
        danger_mask = np.zeros(130, bool)
        late = danger.events([event], danger_mask, owner, 5)[0]
        self.assertTrue(late["cleared"])
        self.assertFalse(late["underThreat"])
        self.assertTrue(late["noReturn"])
        danger_mask[29] = True
        owner[129] = 5
        late = danger.events([event], danger_mask, owner, 5)[0]
        self.assertTrue(late["underThreat"])
        self.assertFalse(late["noReturn"])


class Safety(unittest.TestCase):
    def test_risky_carry_and_shot_line_mirror(self):
        disk = np.array([[0.5, 0.10, -g.NET + 1, 0.2, 0, -4], [2.9, 0.10, -g.NET + 2, 0.2, 0, -2]], "f")
        q = safety.threat(disk, np.array([0, 0]), 0)
        self.assertEqual(q["carried"].tolist(), [True, False])
        self.assertEqual(q["shot"].tolist(), [True, False])
        mirror = disk.copy()
        mirror[:, [0, 2, 3, 5]] *= -1
        rev = safety.threat(mirror, np.array([5, 5]), 5)
        for k in q:
            np.testing.assert_allclose(q[k], rev[k])

    def test_decline_when_safe(self):
        o, p, x, u, b = scene()
        m = clearance.Exit(lambda cue: (12, 0.5))
        o[0, 34] = -20
        for _ in range(4):
            self.assertIs(m.act(o, p, x, u, u), u)
        self.assertIsNone(m.first)
        o[0, 34] = -4
        m.act(o, p, x, u, u)
        state, keys = outletplay.features(m.first[1][None])
        self.assertEqual(keys.shape[:2], (1, len(clearance.ACTIONS)))
        self.assertTrue(np.isfinite(state).all())

    def test_brake_is_a_legal_separate_choice(self):
        o, p, x, u, b = scene()
        prior = u.copy()
        for a in range(len(clearance.ACTIONS)):
            for phase in range(8):
                # The underlying motor reads the preceding command, even after the sweep.
                wrist = prior[0, 5:]
                motor = u.copy()
                motor[0, 5:] = np.clip(u[0, 5:], wrist - student.LIMIT, wrist + student.LIMIT)
                out = clearance.keys(a, phase, o, wrist, u[0, 5:], motor)
                if phase >= len(clearance.CURVE):
                    np.testing.assert_array_equal(out[0, 5:], motor[0, 5:])
                self.assertLessEqual(out[0, 2] + out[0, 4], 1)
                checked(np.pad(out, ((0, 3), (0, 0))), [1, 0, 0, 0])
                self.assertTrue((abs(out[0, 5:] - prior[0, 5:]) <= student.LIMIT).all())
                prior = out
            prior = u

    def test_goal_penalty_dominates_possession(self):
        y = np.zeros((1, outletplay.N + 1, len(safety.FIELDS)), "f")
        for k in ["concede", "safeHold", "clean", "endExit", "moving", "held", "own", "direct"]:
            y[0, 1, safety.FIELDS.index(k)] = 1
        self.assertLess(outletplay.labels(y)[0, 1, 0], -2)
        y[0, -1, safety.FIELDS.index("concede")] = 1
        self.assertFalse(outletplay.screen(dict(scores=y))[0])

    def test_rigid_rotation_respects_stick_speed_and_height(self):
        b = np.zeros((34, 29), "i4")
        b[:, :6] = [1, 2, 3, 4, 1000, 0]
        b[:, 7:10] = [30, 17, 62]
        b[:, 10:13] = [1000, 4, -4000]
        q = relocate.rotate(b, np.array([[0, 1], [-1, 0]]), [1, 2], [5, 6])
        np.testing.assert_array_equal(q[0, :6], [5, 6, -4, 3, 0, 1000])
        np.testing.assert_array_equal(q[0, 7:13], [-55, 17, 35, 4000, 4, 1000])
        self.assertEqual(b[0, 0], 1)
