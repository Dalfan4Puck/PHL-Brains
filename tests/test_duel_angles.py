import unittest
import numpy as np
import torch
from research.duel import angles, anglefit, anglepractice, steering


class Shift:
    def reset(self):
        self.age = 0

    def act(self, o, a, b, belief, u):
        self.age += 1
        u[0, 0] = 1 if self.age % 2 else -1
        return [-3, 0.4, self.age, 1.0]


def make():
    obs = np.zeros((1, 152), "f")
    obs[0, 10] = 1.0
    obs[0, 17] = 3.0
    obs[0, 82] = 3.0
    obs[0, 33:35] = [0, 12]
    obs[0, 80:82] = [2, 1]
    obs[0, 14] = 1.0
    belief = np.zeros((1, 11), "f")
    belief[0, 2] = 1.0
    return obs, belief


class Angle(unittest.TestCase):
    def test_distinct_options_react_and_stop(self):
        for choice in (0, 1, 2):
            o, b = make()
            q = angles.Decide(Shift(), lambda *v: (0, 0.0), lambda x: (choice, 0.4), once=True)
            for i in range(20):
                if i == 5:
                    b[0, :3] = [0, 1, 0]
                if i == 6:
                    b[0, :3] = [0, 0, 1]
                u = np.array([[0, 1, 0, 0, 0, 1, 4, 5]], "f")
                q.act(o, o, o, b, u)
                self.assertEqual(u[0, 0], (1 if i == 3 else -1) if choice == 1 and i in (3, 4) else 0)
                np.testing.assert_array_equal(u[0, 1:], [1, 0, 0, 0, 1, 4, 5])
            self.assertEqual(q.changes, 2 if choice == 1 else 0)
            self.assertEqual(q.first[0], 3)
            self.assertEqual(q.first[1].shape, (197,))
            f = anglefit.features(torch.from_numpy(q.first[1][None]))
            self.assertEqual(f.shape, (1, 3, 11))
            self.assertFalse(f[0, 0, 3:].any())
            self.assertEqual(f[0, 1, 3].item(), 1.0)
            q.reset()
            self.assertIsNone(q.first)
            self.assertEqual(q.changes, 0)

    def test_reconsider_after_half_second(self):
        seen = []

        def choose(x):
            seen.append(x)
            return 1, 1.0

        q = angles.Decide(Shift(), lambda *v: (0.0, 0.0), choose)
        o, b = make()
        for _ in range(19):
            u = np.zeros((1, 8), "f")
            q.act(o, o, o, b, u)
        self.assertEqual(len(seen), 2)
        self.assertEqual(q.changes, 16)

    def test_intervention_credit_and_control(self):
        v = np.zeros((1, 4, len(anglepractice.FIELDS)), "f")
        c = np.array([[0, 1, 1, 0]])

        def setvalue(key, values):
            v[0, :, anglepractice.FIELDS.index(key)] = values

        setvalue("clock", 220.0)
        setvalue("own", [0.25, 0.25, 1.0, 0.25])
        setvalue("lateHit", [0, 1, 0, 0])
        setvalue("goal", [0, 0, -1, 0])
        result = anglefit.targets(v, c)
        self.assertEqual(result[0, 1, 0], 0.0)
        self.assertLess(result[0, 2, 0], 0.0)
        setvalue("lateClear", [0, 1, 0, 0])
        result = anglefit.targets(v, c)
        self.assertGreater(result[0, 1, 0], 0.0)
        c[0, 1] = 0
        self.assertEqual(anglefit.targets(v, c)[0, 1, 0], 0.0)
        self.assertEqual(anglefit.totals(v[0, 1:2])["stops"], 1)

    def test_repeats_both_matter(self):
        v = np.zeros((10, 4, len(anglepractice.FIELDS)), "f")
        v[:, :, anglepractice.FIELDS.index("clock")] = 220.0
        v[:, 1, anglepractice.FIELDS.index("own")] = 0.5
        data = dict(scores=v, changes=np.ones((10, 4), "i"))

        def test():
            return anglefit.assess(data, np.ones(10, "i"), np.ones(10, bool))["passed"]

        self.assertTrue(test())
        v[:, 3, anglepractice.FIELDS.index("own")] = 0.6
        self.assertFalse(test())

    def test_illegal_rollout_shape_rejected(self):
        with self.assertRaises(ValueError):
            anglefit.features(torch.ones(1, 199))

    def test_cached_player_is_independent(self):
        from copy import copy

        a = steering.Challenge([])
        b = copy(a)
        b.age = 3
        a.reset()
        self.assertEqual(b.age, 3)
