"""Changing which stick we see must leave the player and the ownership convention alone."""

from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and torch") from exc

from research.duel import bladecue, sides, rounds, secondlook


class Reads(unittest.TestCase):
    def test_nearby_blade_can_move_while_its_body_does_not(self):
        k = sides.LOOK
        z = np.zeros((k, 152), "f")
        z[:, 14] = 1
        z[:, 16] = 2
        z[:, 80:82] = [-0.5, 4.3]
        z[:, 86:88] = [0, 2]
        z[:, 88] = 0.1
        other = np.zeros_like(z)
        # Opponent approaching along our forward axis. In their own frame
        # the direction toward the goal is also forward.
        other[:, 14] = 1
        other[:, 10] = 1
        other[:, 26] = 0.1
        v, angle = bladecue.taped(z, other)
        self.assertEqual(angle.shape, (2,))
        blast = v[None]
        bladecue.verify(blast)
        self.assertTrue((v[0, :, 86] < 0).all())
        self.assertTrue((v[1, :, 86] > 0).all())
        np.testing.assert_array_equal(v[0, :, 80:86], v[1, :, 80:86])
        np.testing.assert_allclose(v[0, :, 88], v[1, :, 88], rtol=0.0001)
        blast[0, 1, -1, 85] += 1.0
        with self.assertRaises(ValueError):
            bladecue.verify(blast)

    def test_pressure_trials_use_reserved_games_only(self):
        sample = dict(game=np.array([1, 7, 7, 7, 14]), tick=np.array([30, 41, 42, 401, 50]))
        values = rounds.positions([sample], 3, 2066)
        self.assertEqual(sorted(v[2] for v in values), [7, 7, 14])
        with self.assertRaises(ValueError):
            rounds.positions([sample], 4, 2066)

    def test_physics_before_the_first_change(self):
        def state():
            pose = SimpleNamespace(b=np.zeros(5), f=np.zeros(6), spin=np.ones(7))
            return SimpleNamespace(
                frames=[pose],
                raw=[np.zeros((3, 623)) for _ in range(3)],
                commands=[np.zeros((10, 10)) for _ in range(3)],
            )

        a, b = state(), state()
        self.assertFalse(rounds.check(a, b, 0)["change"])
        b.commands[1][5, 0] = 1
        self.assertTrue(rounds.check(a, b, 0)["early"])
        self.assertFalse(rounds.check(a, b, 1)["early"])
        self.assertTrue(rounds.check(a, b, 1)["change"])
        b.raw[2][0, 4] = 0.3
        self.assertFalse(rounds.check(a, b, 1)["early"])
        b.raw[0][2, 4] = 0.06
        self.assertTrue(rounds.check(a, b, 1)["early"])

    def test_two_controlled_endings_in_one_shift(self):
        def one(n):
            row = dict(
                ticks=750,
                events=dict(
                    defender=dict(
                        hits=[
                            dict(tick=t, held=True, separated=True, beaten=True) for t in [100, 500][:n]
                        ],
                        control=[[100, 200], [500, 600]][:n],
                    ),
                    carrier=dict(control=[]),
                ),
            )
            return {"defender": secondlook.counts(row, "defender")}

        past = dict(a=one(2), b=one(1), c=one(0), d=one(0))
        next_ = dict(a=one(0), b=one(1), c=one(2), d=one(0))
        v = secondlook.paired(past, next_)
        self.assertEqual(v["all_oursAtEnd"], dict(beforeOnly=1, both=1, afterOnly=1, neither=1))
        self.assertEqual(v["late_heldAtEnd"], v["all_oursAtEnd"])
        self.assertEqual(v["late_heldEndedLoose"]["neither"], 4)
        with self.assertRaises(ValueError):
            secondlook.paired(past, {})
