"""Use native shots and checks, including failed follow-throughs."""

import json
import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc

from research.duel import threat


def attempt(tick, actor=0, on=True):
    return dict(
        event="shot",
        tick=tick,
        actor=actor,
        onTarget=on,
        speed=16.8,
        distant=True,
        result="keeper",
        placed=False,
        corner=False,
    )


class Review(unittest.TestCase):
    def test_just_the_shooters_credited_shots(self):
        s = threat.finish([attempt(0, 5), attempt(3), attempt(7, on=False)], 0)
        self.assertEqual((s["shots"], s["targets"], s["saves"]), (2, 1, 1))
        self.assertEqual((s["thrown"], s["onFromEight"]), (2, 1))
        self.assertEqual(s["speed"], 33.6)

    def test_end_exclusive_and_only_checks_before_the_shot(self):
        r = np.zeros((30, 105))
        r[3, 103:105] = 1
        h = [dict(tick=9, held=True), dict(tick=11, held=False), dict(tick=18, held=True)]
        s = threat.swings(r, 0, [attempt(12, 5), attempt(17)], h, 100)[0]
        self.assertEqual(s["tick"], 10)
        self.assertFalse(json.loads(json.dumps(s))["earlyEnd"])
        self.assertTrue(s["checked"])
        self.assertFalse(s["stripped"])
        self.assertTrue(s["shot"] and s["target"])
        late = threat.swings(r, 0, [attempt(s["end"])], h, 100)[0]
        self.assertTrue(late["stripped"])
        self.assertFalse(late["shot"])
        self.assertEqual(threat.swings(r[:, :101], 0, [], [], 100), [])
        with self.assertRaises(ValueError):
            threat.swings(r, 0, [], [], 95)

    def test_shot_before_swing_and_later_goal_are_distinct(self):
        r = np.zeros((30, 105))
        r[5:8, 103] = [1, 2, 3]
        r[6, 104] = 1
        shots = [attempt(14), attempt(17), attempt(21), attempt(25, 5)]
        moves, trace, q = threat.attribution(r, 0, shots, [], 100, 1)
        self.assertEqual(moves[0]["firstChanged"], 20)
        self.assertEqual([t["during"] for t in trace], [False, False, True])
        self.assertEqual((q["beforeFirstSwing"], q["onDuringSwing"]), (1, 1))
        self.assertEqual((q["goalDuringSwing"], q["goalNoScoringRelease"]), (0, 1))
        shots[2]["result"] = "goal"
        self.assertEqual(threat.attribution(r, 0, shots, [], 100, 1)[2]["goalDuringSwing"], 1)
        with self.assertRaises(ValueError):
            threat.attribution(r, 0, shots, [], 100, 0)
        self.assertEqual(threat.attribution(r[:, :90], 0, shots, [], 100, 1)[2]["goalOtherShot"], 1)

    def test_the_clock_keeps_short_swings(self):
        r = np.zeros((30, 105))
        r[26, 103] = 1
        s = threat.swings(r, 5, [], [], 98)[0]
        self.assertEqual(s["end"], 98)
        self.assertTrue(s["earlyEnd"])
        self.assertFalse(s["shot"] or s["changed"])
