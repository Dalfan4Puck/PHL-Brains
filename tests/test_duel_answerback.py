import unittest
import numpy as np

from research.duel import answerback as a, duelnet as d, followclock


class TestResponses(unittest.TestCase):
    def test_groups_and_no_hidden_lesson(self):
        # Changing either seat of a game can never change its own assigned reply.
        g = np.repeat([1, 2, 3, 4, 5, 6, 7], 2)
        role = np.tile([1, 2], len(g) // 2)
        split = a.groups(g, g % 7 == 0)
        np.testing.assert_array_equal(split[::2], [0, 1, 2, 0, 1, 2, -1])

        def run(effect):
            trace = {}

            def fit(name, used, labels, skip):
                self.assertFalse((used & (split == -1)).any())
                self.assertFalse((used & np.isin(split, skip)).any())
                self.assertTrue((role[used] == a.KINDS[name]).all())
                trace[(name, skip)] = labels[..., 0].copy()
                # Encode the choice of a model influenced by the changed row.
                changed = bool((labels[used, ..., 0] > 1).any())
                return np.where(role == a.KINDS[name], 2 if changed else 1, 0), None

            a.response(effect, role, split, fit)
            return trace

        x = np.zeros((len(g), 3, 3, 1))
        x[:, :, 1, 0] = 0.7
        x[:, :, 2, 0] = 3
        ordinary = run(x)
        x[:2, :, :, :] += 20
        other = run(x)
        # Difference due to the student's own ordinary response, with the same teacher.
        for key in [("protect", ()), ("recheck", ())]:
            np.testing.assert_allclose(other[key][:2] - ordinary[key][:2], 20.0)
        self.assertFalse(np.array_equal(other[("protect", ())][2:4], ordinary[("protect", ())][2:4]))
        with self.assertRaises(ValueError):
            a.groups(g[:-1], g[:-1] % 7 == 0)
        with self.assertRaises(ValueError):
            a.groups(g, g % 7 != 0)

    def test_credit_for_recovery_and_late_clear(self):
        y = np.zeros((2, 3, 3, len(d.ice.COLS)), "f")
        y[..., d.COL("clock")] = 150
        y[0, 1, 0, d.COL("clean")] = 1
        y[0, 2, 0, d.COL("urgent")] = 1
        y[0, 2, 0, d.COL("lateClear")] = 1
        y[0, 2, 1, d.COL("direct")] = 1
        y[0, 1, 2, d.COL("swings")] = 1
        made = np.ones((2, 3, 3), bool)
        made[:, 0] = False
        q = a.credit(dict(matrix=y, repeat=y[:, 0, 0], made=made))
        self.assertGreater(q[0, 1, 0, 0], 0)
        self.assertGreater(q[0, 2, 0, 0], 0)
        self.assertEqual(q[0, 2, 1, 0], 0)
        self.assertLess(q[0, 1, 2, 0], 0)
        np.testing.assert_array_equal(q[:, 0], 0)
        old = dict(
            own=1, movingFree=1, margin=0, swings=1, clean=1, clearOrWin=0, goalsAgainst=0, goal=1
        )
        new = dict(old, margin=1, changed=10, clean=2)
        self.assertTrue(a.defends(old, new))
        for bad in [
            dict(margin=-1),
            dict(changed=9),
            dict(clean=1),
            dict(swings=2),
            dict(goalsAgainst=1),
            dict(own=0.9),
        ]:
            self.assertFalse(a.defends(old, dict(new, **bad)))

    def test_phases(self):
        cmd = np.zeros((21, 8), int)
        cmd[1:4, 6] = [500, -50, 260]
        cmd[2:4, 7] = [300, 0]
        np.testing.assert_array_equal(followclock.clocks(cmd, 2), [0, 1])
        with self.assertRaises(ValueError):
            followclock.clocks(cmd, 1)
