"""Control in the first battle and any later return use different clocks."""

import unittest
from dataclasses import replace
from copy import deepcopy

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import firststride as fs, lessonboard, regains


class FirstStride(unittest.TestCase):
    def test_return_before_long_hold(self):
        for us in (0, 5):
            other = 5 - us
            who = np.array([other] * 10 + [us] * 24 + [-1] * 2 + [other] + [us] * 70 + [other] * 53)
            data = regains.note(who, 14, 10, us)
            result = fs.trace(data, us)
            self.assertEqual((result["marked"], result["won"], result["again"]), (1, 0, 1))
            self.assertEqual((result["early"], result["control"], result["secured"]), (20, 90, 0))
            self.assertEqual(fs.trace(data, other)["marked"], 0)
            self.assertEqual(fs.trace(data, other)["early"], 0)
            data[4] = -1
            with self.assertRaisesRegex(ValueError, "return"):
                fs.trace(data, us)

    def test_late_read_cannot_overwrite_rival_return(self):
        y = np.array([0] * 8 + [5, -1, 0] + [5] * 110)
        c = regains.note(y, 12, 8, 5)
        e = fs.trace(c, 5)
        self.assertEqual((e["won"], e["safe"], e["secured"], e["early"]), (0, 0, 1, 100))
        c2 = regains.note(np.array([0] * 8 + [5] * 99), 11, 8, 5)
        e2 = fs.trace(c2, 5)
        self.assertEqual((e2["won"], e2["safe"], e2["short"]), (1, 0, 1))

    def test_tie_gap_and_mistaken_read(self):
        y = np.array([0] * 8 + [5] * 22 + [-1] + [5] * 49 + [-1] * 30)
        e = fs.trace(regains.note(y, 10, 8, 5), 5)
        self.assertEqual((e["won"], e["safe"], e["early"], e["longest"]), (0, 1, 69, 49))
        q = regains.note(np.array([5] * 150), 12, -1, 5)
        e = fs.trace(q, 5)
        self.assertEqual((e["marked"], e["won"], e["safe"], e["early"]), (0, 0, 0, 100))
        q[300] = 5
        with self.assertRaises(ValueError):
            fs.trace(q, 5)

    def test_before_the_action_only(self):
        y = np.array([5] * 18 + [0] * 120)
        cs = np.stack([regains.note(y, 22, 18, 0)] * 3)
        cs[1, 5 + 22] = 5
        self.assertTrue(fs.comparable(cs))
        cs[2, 5 + 21] = 5
        self.assertFalse(fs.comparable(cs))

    def test_gate_requires_both_copies(self):
        choice = dict(early=10, margin=4, moving=6, won=7, allowed=1, difference=0, reversals=10)
        base = dict(choice, early=8, margin=1, moving=5)
        r = dict(n=103, changed=21, original=base, repeat=base, chosen=choice)
        self.assertTrue(fs.passes(r))
        for key in choice:
            clash = deepcopy(choice)
            clash[key] += 1 if key in ("allowed", "reversals") else -3
            self.assertFalse(fs.passes(dict(r, chosen=clash)), key)
        self.assertFalse(fs.passes(dict(r, repeat=choice)))

    def test_board_fixtures(self):
        for study in lessonboard.STUDIES:
            left, right = lessonboard.match(study)
            self.assertNotEqual(left, right)
            wrong = replace(study, role="carrier" if study.role == "defender" else "defender")
            with self.assertRaisesRegex(ValueError, "Wrong player"):
                lessonboard.match(wrong)
            self.assertEqual(len(study.cuts), len({k for k, *_ in study.cuts}))

    def test_share_includes_loose_race(self):
        blank = {
            field: 0
            for field in "control attackingTime moving skating moves kept flicks targets gf ga direct strip disruptions lastResort urgent".split()
        }
        q = dict(
            defender=dict(blank, control=25, attackingTime=30),
            ticks=100,
            events=dict(defender=dict(hits=[]), carrier=dict(control=[[0, 30]], hits=[])),
        )
        r = lessonboard.figures({"start": q}, [], "defender")
        self.assertEqual((r["loose"], r["share"]), (0.45, 25))
        q["ticks"] = 50
        with self.assertRaisesRegex(ValueError, "Impossible"):
            lessonboard.figures({"start": q}, [], "defender")
