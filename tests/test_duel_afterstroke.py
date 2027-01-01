import unittest

import numpy as np

from research.duel import afterstroke as s


class TestStroke(unittest.TestCase):
    def test_one_group_per_first_change(self):
        def row(t):
            fields = dict.fromkeys(s.crossover.FIELDS, 0)
            fields.update(control=t, attackingTime=100 - t, lastResort=0, urgent=0)
            return dict(defender=fields, events={"defender": {"hits": []}})

        p = {
            "b": dict(previous="own", read={"action": 2}),
            "a": dict(previous="other", read={"action": 2}),
        }
        old = dict(a=row(20), b=row(36), extra=row(1))
        new = dict(a=row(25), b=row(44), extra=row(100))
        q = s.directions(p, old, new, "defender")
        self.assertEqual(q["action"]["2"]["n"], 2)
        self.assertEqual(q["action"]["2"]["change"]["margin"], 26)
        self.assertEqual(q["previous"]["own"]["change"]["control"], 8)
        self.assertEqual(s.directions({}, old, new, "defender"), {})
        with self.assertRaises(ValueError):
            s.directions(p, old, {}, "defender")

    def test_physics_cut_at_impact(self):
        own = np.arange(150) < 45
        rival = np.arange(150) >= 90
        a = s.rates(dict(own=own, rival=rival, moving=own, skating=own), 5)
        self.assertEqual(list(a), ["0", "10", "30", "40", "100"])
        self.assertEqual(a["30"]["margin"], 10)
        self.assertEqual(a["40"]["margin"], -15)
        self.assertEqual(a["40"]["loose"], 45)
        self.assertEqual(a["100"]["ticks"], 45)
        self.assertEqual(a["100"]["full"], 0)
        r = s.windows([dict(before=a, after=a)] * 2)
        self.assertEqual(r["40"]["after"]["ticks"], 120)
        self.assertEqual(r["100"]["before"]["ticks"], 90)
        self.assertEqual(sum(v["after"]["ticks"] for v in r.values()), 290)

    def test_goal_does_not_extend_control(self):
        z = np.repeat(True, 8)
        a = s.rates(dict(own=z, rival=~z, moving=z, skating=z), 2)
        self.assertEqual(a["0"]["own"], 6)
        self.assertEqual(a["10"]["ticks"], 0)
        self.assertEqual(a["100"]["margin"], 0)
        with self.assertRaises(ValueError):
            s.rates(dict(own=z, rival=z, moving=z, skating=z), 3)
        with self.assertRaises(ValueError):
            s.rates(dict(own=z), 8)

    def test_must_be_a_real_change(self):
        r = np.zeros((4, 93), "f")
        r[2, 89:] = [-21, 0.05, 3, 1]
        self.assertEqual(s.selected(r, 2)["action"], 1)
        for v in ([-11, 0.05, 1, 1], [-26, 0.05, 1, 0], [-36, 0.05, 1, 1], [-26, 0.05, 0, 1]):
            r[2, 89:] = v
            with self.assertRaises(ValueError):
                s.selected(r, 2)
        self.assertIsNone(s.first_change(None, None, None, None, None, {"early": 1}))
