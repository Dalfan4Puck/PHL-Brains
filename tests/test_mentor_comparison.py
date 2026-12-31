"""Paired input checks for the fixed five-player comparison."""

import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Hockey measurements need NumPy") from exc

from research.mentor.results import first, prefix, passes, contrast


class Inputs(unittest.TestCase):
    def setUp(self):
        self.left = {
            "commands": np.zeros((4, 10, 12), "f"),
            "wrists": np.zeros((13, 10, 4), "f"),
            "ticks": np.zeros((13, 623), "f"),
            **{k: np.zeros((5, 2), "f") for k in ["b", "f", "spin", "extra"]},
        }
        self.right = {k: v.copy() for k, v in self.left.items()}

    def test_equal_and_negative_zero(self):
        self.assertEqual(prefix(self.left, self.right, 5), {})
        self.right["ticks"][2, 0] = -0.0
        self.assertEqual(prefix(self.left, self.right, 5), {"ticks": 2})
        self.assertEqual(first(self.left["ticks"], self.left["ticks"][:7]), 7)

    def test_boundary(self):
        self.right["commands"][3, 5, 7] = 2.3
        self.right["ticks"][10, 20] = 0.02
        self.right["f"][4, 1] = 2
        self.assertEqual(prefix(self.left, self.right, 5), {})
        self.right["ticks"][9, 20] = 0.002
        self.right["wrists"][9, 0, 0] = 1
        self.right["extra"][3, 0] = 4
        self.right["commands"][3, 0, 3] = 1
        self.assertEqual(
            prefix(self.left, self.right, 5),
            {
                "command": 3,
                "firstPossibleSample": 10,
                "differentSlots": [0, 5],
                "ticks": 9,
                "wrists": 9,
                "extra": 3,
            },
        )

    def test_first_command(self):
        self.right["commands"][0, 0, 7] = 0.5
        self.right["ticks"][0, 20] = 0.01
        self.assertEqual(prefix(self.left, self.right, 0), {})
        self.right["b"][0, 0] = 1
        self.assertEqual(prefix(self.left, self.right, 0)["b"], 0)


class Comparison(unittest.TestCase):
    def test_plan(self):
        a = {
            f"1v1-G00{i}-200:{s}": dict(heldFromHitShift=0, combined=0, moving=50)
            for i in [1, 2]
            for s in ["red", "blue"]
        }
        b = {k: dict(heldFromHitShift=1, combined=1, moving=50) for k in a}
        r = contrast(a, b, {"1v1-G002-200:red": {"ticks": 1}}, True)
        self.assertTrue(r["meetsPlan"])
        self.assertFalse(r["meetsWithoutAffectedSeats"])
        self.assertEqual(r["paired"]["firstHoldMatrix"], [[0, 4], [0, 0]])
        d = r["delta"]
        for k in ["retouchClear", "movingOutside50"]:
            self.assertFalse(passes(d | {k: -1}, False))
        self.assertFalse(passes(d | dict(combined=0), True))
        self.assertFalse(passes(d | dict(moving=-1), True))
        self.assertTrue(passes(d | dict(combined=0, moving=-1), False))


class Return(unittest.TestCase):
    def test_clear_face_late(self):
        from research.mentor.outcomes import friction

        own = np.ones(50, bool)
        pulse = own.copy()
        pulse[5:25] = False
        face = own.copy()
        face[25:38] = False

        def count():
            v = friction(own, pulse, face, own)
            return tuple(v[k] for k in ("retouchClear", "anyReturnClear", "firstReturnClear"))

        self.assertEqual(count(), (1, 0, 0))
        pulse[39:42] = False
        self.assertEqual(count(), (1, 1, 0))
        face[25] = True
        self.assertEqual(count(), (1, 1, 1))
        own[48] = False
        self.assertEqual(count(), (0, 0, 0))
