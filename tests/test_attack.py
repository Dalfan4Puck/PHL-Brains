"""Recompute flight outcomes from small records with different command and event clocks."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from research.flight import attack, attack_check, web_attack


@unittest.skipIf(np is None, "Requires NumPy")
class AttackTests(unittest.TestCase):
    def examples(self):
        rows = []
        for event, release, trigger in [
            (1, 20, 31),
            (1, 21, 31),
            (6, 19, 32),
            (6, 20, 33),
            (2, 20, 31),
            (2, 20, -1),
            (0, -1, 33),
            (0, -1, -1),
        ]:
            n = 12
            first = 1 if event else -1
            tape = np.zeros((40, 43), "<f4")
            if trigger >= 0:
                tape[trigger, 16] = 1
            obs = np.zeros((n, 160), "<f8")
            obs[:, 0] = np.arange(n) / 30
            obs[:, 31] = 12.0
            shot = (
                [int(bool(event)), release, 9, 32, 1, 1, 0, event, 1, 0.9, 0.2, 30]
                if event
                else [0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1]
            )
            flags = np.zeros((n, 2), np.uint8)
            if event:
                flags[first:] = 1
            rows.append(
                dict(
                    row=len(rows),
                    game=105,
                    first=first,
                    attempts=int(bool(event)),
                    shot=np.asarray(shot, "<f4"),
                    obs=obs,
                    ctrl=np.zeros((n, 8), "<f4"),
                    flags=flags,
                    data=tape,
                )
            )
        return attack.combine(rows)

    def test_goal_event_and_plane(self):
        d = attack_check.validate(self.examples())
        m = attack.outcomes(d)
        self.assertEqual(np.flatnonzero(m["direct"]).tolist(), [0, 1, 2])
        self.assertEqual(np.flatnonzero(m["other"]).tolist(), [3, 4, 6])
        self.assertEqual(np.flatnonzero(m["saves"]).tolist(), [5])
        self.assertEqual(np.flatnonzero(m["lost"]).tolist(), [7])
        self.assertEqual(int(m["inside"].sum()), 0)

    def test_last_contact_tick_is_at_the_end_of_a_step(self):
        d = self.examples()
        m = attack.outcomes(d)
        self.assertEqual(np.flatnonzero(m["quickHard"]).tolist(), [0, 2])
        self.assertEqual(np.flatnonzero(m["hard"]).tolist(), [0, 1, 2])
        d["shot"][0, 3] = 31.99
        self.assertFalse(attack.outcomes(d)["quickHard"][0])

    def test_malformed_starts(self):
        for field, key, value in [
            ("pos", 1, 0),
            ("ticks", 1, 39),
            ("row", 1, 0),
            ("game", 0, 114),
            ("shot", (2, 1), 40),
            ("shot", (0, 7), 8),
            ("ctrl", (1, 0), 2.0),
            ("flags", (1, 0), 0),
            ("obs", (1, 0), 0.1),
            ("obs", (0, 8), np.nan),
            ("first", 0, -2),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                d = self.examples()
                d[field][key] = value
                attack_check.validate(d)

    def test_matching_includes_the_observation_but_excludes_the_swing(self):
        d = self.examples()
        w = self.examples()
        w["ctrl"][1, 0] = 1
        w["obs"][13, 4] += 0.021
        w["flags"][84, 1] = 1
        w["first"][6] = 1
        eq, steady = attack_check.pairs(d, w)
        self.assertEqual(np.flatnonzero(~eq).tolist(), [6])
        self.assertEqual(np.flatnonzero(~steady).tolist(), [1, 6, 7])
        w["row"][0] = 9
        with self.assertRaises(ValueError):
            attack_check.pairs(d, w)

    def test_viewer_reconstructs_both_sticks_and_clocks(self):
        d = self.examples()
        d["data"][:2, [0, 2, 10, 12, 26, 28, 32, 34, 18, 20, 1]] = np.arange(1, 12)
        d["data"][1, [6, 35]] = 1
        rows = web_attack.records([d, d, d])
        q = rows[0]["arms"][1]
        self.assertEqual((q["first"], q["release"], q["goal"]), (3, 20, 31))
        self.assertTrue(q["quickHard"])
        self.assertEqual(q["track"][:12], [100 * i for i in range(1, 12)] + [0])
        self.assertEqual(q["track"][12:24], [0] * 11 + [3])
        self.assertEqual(rows[-1]["arms"][0]["first"], -1)
        self.assertEqual(rows[-1]["arms"][0]["goal"], -1)
