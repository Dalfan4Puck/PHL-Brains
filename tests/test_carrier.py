"""Carrier's sensors, action bounds and trajectory lessons. No native host needed."""

from pathlib import Path
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.drive.check import data
    from examples.release.skater import SHOT
    from research.carrier import control, forward, lessons, player
    from research.teamplay import checked


WEIGHTS = Path(__file__).resolve().parents[1] / "research/carrier/tracking.npz"


@unittest.skipIf(np is None, "Needs NumPy")
class Tracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = data()["obs"][:, :152].astype("f")
        cls.learner = forward.load(WEIGHTS)

    def test_motion_changes_predictions(self):
        o = self.obs[:64].copy()
        previous = np.tile([0.0, 42.0, 4.0], (len(o), 1))
        commands = np.zeros((len(o), 8), "f")
        commands[:, 5:] = previous

        def forecast():
            return forward.predict(self.learner, forward.state(o, o[:, 13:15], previous, commands))

        a = forecast()
        o[:, 19] += 5
        b = forecast()
        commands[:, 7] -= 12
        c = forecast()
        self.assertEqual(a.shape, (3, 64, 11))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreater(np.mean(abs(a[:, :, 7] - b[:, :, 7])), 0.025)
        self.assertGreater(np.mean(abs(c[:, :, 5] - b[:, :, 5])), 0.015)

    def test_loose_puck_coming_and_going(self):
        o = self.obs[0].copy()
        o[[15, 16, 17, 18, 19, 20, 22, 23]] = (0.0, 2.0, 2.0, 0.075, 0.0, -6.0, 6.0, 6.0)
        self.assertGreater(control.arriving(o), 0.9)
        o[20] *= -1
        self.assertEqual(control.arriving(o), 0.0)

    def test_continuous_stroke_and_recovery(self):
        f = control.Feedback(WEIGHTS)
        old = np.array([0.0, 42.0, 18.0], "f")
        memory = tuple(np.zeros(70))
        for k, row in enumerate(self.obs[:80]):
            o = row.copy()
            o[9] = 0
            u = np.array([0, 1, 1, 0, 0, old[0], old[1], old[2]], "f")
            u[6:] = np.clip(old[1:] + [0.5, 2.0], control.LOW, control.HIGH)
            memory = f.step(o, u, memory, (SHOT,) if k % 3 else ())
            self.assertTrue((abs(u[5:] - old) <= [1.001, 14.001, 27.001]).all())
            self.assertTrue(np.isfinite(u).all())
            self.assertEqual(list(u[:5]), [0, 1, 1, 0, 0])
            old = u[5:].copy()
        self.assertGreater(f.shot_checks, 0)
        f.reset()
        self.assertIsNone(f.last)
        self.assertEqual(f.checks, 0)

    def test_release_yields_when_puck_is_gone(self):
        f = control.Feedback(WEIGHTS)
        o = self.obs[0].copy()
        o[[9, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 29, 40]] = (
            0,
            0,
            8,
            8,
            0.08,
            0,
            18,
            18,
            -10,
            0,
            1.5,
            0.1,
            6.5,
            0,
        )
        u = np.array([0, 1, 0, 0, 0, 0, 35, 6], "f")
        memory = (0.0,) * 70
        f.step(o, u, memory, ())
        returned = f.step(o, u, memory, (SHOT,))
        self.assertLess(returned[31], 0)
        self.assertEqual(f.cancelled, 1)

    def test_only_learning_starts(self):
        for name in ("D01", "1v0-G085-33", "EXAM-1v1-G080-32", "1v1-G113-1", "1v0-G150-2"):
            with self.assertRaises(ValueError):
                lessons.training_start(name)
        self.assertEqual(lessons.training_start("1v0-G072-19979"), "1v0-G072-19979")

    def test_supervision_needs_contact_and_a_long_recovery(self):
        n = 300
        hits = np.zeros((n, 10), bool)
        owner = np.zeros(n, int) - 1
        owner[50:115] = 0
        owner[200:234] = 0
        hits[200, 0] = True
        self.assertFalse(lessons.supervision(90, hits, owner, 0, []).any())
        hits[60, 0] = True
        m = lessons.supervision(90, hits, owner, 0, [55])
        self.assertEqual(m[18], 1)
        self.assertEqual(m[34], 1)
        self.assertEqual(m[35], 0)
        self.assertEqual(int((m == 2).sum()), 12)
        self.assertEqual(m[67], 0)

    def test_empty_slots_are_never_played(self):
        class Stub:
            def reset(self):
                return None

            def step(self, obs, roles):
                return np.zeros((4, 8), "f")

        subject = player.Player(Stub(), control.Feedback(WEIGHTS))
        subject.reset()
        roles = np.array([1, 0, 0, 0])
        obs = np.zeros((4, 152), "f")
        obs[0] = self.obs[0]
        for r in self.obs[:3]:
            obs[0] = r
            controls = checked(subject.step(obs, roles), roles)
            self.assertFalse(controls[1:].any())
        with self.assertRaises(ValueError):
            subject.step(obs, np.array([1, 1, 0, 0]))

    def test_single_observation_adapter_can_resume_cold(self):
        from research.carrier.pickup import Pickup

        row = np.r_[self.obs[0], np.zeros(8)].astype("f")
        before = row.copy()
        npc = Pickup()
        first = npc(row)
        self.assertEqual(first.shape, (8,))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(before, row)
        npc(row)
        npc.reset()
        np.testing.assert_array_equal(first, npc(row))
        with self.assertRaises(ValueError):
            npc(row[:152])
        row[10] = 0
        with self.assertRaises(ValueError):
            npc(row)

    def test_skate_encoding_and_mirror(self):
        from research.carrier.stride import encode, MOTORS, features

        np.testing.assert_array_equal(encode(MOTORS), np.arange(72))
        obs = self.obs[:15].copy()
        left = features(obs, obs[:, 13:15])
        obs[:, [3, 10, 11, 13, 15, 19, 24, 27, 30, 33, 37]] *= -1.0
        np.testing.assert_allclose(left, features(obs, obs[:, 13:15]), atol=1e-5)

    def test_step_position_changes_with_skate_keys(self):
        from research.carrier.meet import project, evaluate, puck_path

        o = self.obs[0].copy()
        o[[2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 29]] = [
            2,
            0,
            2,
            0.7,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            3,
            3,
            0.08,
            2,
            3,
            1.0,
        ]
        options = np.array([[0, 1, 1, 0, 0], [0, 0, 0, 1, 1]], "f")
        paths = project(o, o[13:15], options[0], options)
        self.assertGreater(paths[-1, 0, 2], paths[-1, 2, 2] + 0.25)
        self.assertTrue(np.isfinite(evaluate(o, paths)).all())
        x, z = puck_path(o, np.array([0.1, 0.25]))
        self.assertTrue((x > 0).all() and (z > 3).all())
        o[11] = 22.0
        xr, zr = puck_path(o, np.array([0.1, 0.25]))
        self.assertLess(xr[1], x[1])
        np.testing.assert_allclose(zr, z)
