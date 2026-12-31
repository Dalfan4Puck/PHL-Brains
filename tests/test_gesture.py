"""A two-command contest must fit live limits and learn from physical consequences."""

from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Need PyTorch and NumPy") from exc

from tests.test_observer import sample
from research.duel import gesture, tip, motion, retain, secure, settle
from research.mentor import student


def case():
    o = sample()[:1, 0]
    order = np.zeros((1, 8), "f")
    old = order[:, 5:8]
    x = motion.sensors(o, old, 1)
    a = motion.command(o, old, order)
    net = motion.Motion(x.shape[-1], a.shape[-1], width=16).eval()
    stats = tuple(f(k, "f") for k in (x.shape[-1], a.shape[-1], (3, 6)) for f in (np.zeros, np.ones))
    return o, old, order, (net, stats, {})


class Interventions(unittest.TestCase):
    def test_reopen_hands_without_teleporting(self):
        for hand in (-1, 1):
            q = {
                "raw": np.zeros((1, 92), "f"),
                "keys": np.zeros((1, 12, 2, 8), "f"),
                "prior": np.zeros((1, 3), "f"),
                "seat": np.array([1]),
            }
            q["raw"][0, 10] = hand
            q["keys"][0, :, 1, 5:8] = np.array([1, 11.5, 17]) * np.arange(1, 13)[:, None].clip(1, 4)
            moves = gesture.commands(q, 0)
            np.testing.assert_array_equal(moves[0], q["keys"][0, :, 1, 5:8])
            np.testing.assert_array_equal(moves[1, :2], np.zeros((2, 3)))
            self.assertEqual(moves[5, 1, 2], 17 * hand)
            self.assertLessEqual((abs(np.diff(moves, axis=1, prepend=0)) - student.LIMIT).max(), 1e-4)
            self.assertTrue((moves <= student.HI).all() and (moves >= student.LO).all())
            np.testing.assert_allclose(moves[:, 11], np.broadcast_to(moves[0, 11], moves[:, 11].shape))

    def test_abort_if_the_opponent_lost_the_puck(self):
        o, _, order, _ = case()
        y = np.zeros((1, 21), "f")
        y[0, 2] = 0.92
        tracker = SimpleNamespace(n=3, blade=np.zeros((1, 4), "f"))
        policy = tip.Grip((lambda *args: (5, 0.38), dict(carry=False, contest=True)))
        a = policy.act(o, order, order, y, tracker)
        self.assertTrue(policy.output[-1])
        self.assertGreater(abs(a[0, 7]), 5)
        y[0, 2] = 0.02
        y[0, 1] = 0.91
        b = policy.act(o, a, order, y, tracker)
        np.testing.assert_array_equal(b, order)
        self.assertIsNone(policy.remaining)
        # No automatic new attempt while the original gesture is cooling down.
        y[0, 2] = 0.9
        y[0, 1] = 0.04
        np.testing.assert_array_equal(policy.act(o, b, order, y, tracker), order)
        policy.reset()
        self.assertTrue(policy.act(o, b, order, y, tracker)[0, 7])

    def test_no_swats_on_a_far_puck_or_disabled_role(self):
        o, _, order, _ = case()

        def fail(*args):
            self.fail("Unexpected contest")

        player = tip.Grip((fail, dict(carry=True, contest=False)))
        tracker = SimpleNamespace(n=5, blade=np.array([[2.0, 0, 2.0, 0]], "f"))
        y = np.zeros((1, 21), "f")
        for r in (0, 1, 2):
            y.fill(0)
            y[0, r] = 1
            np.testing.assert_array_equal(player.act(o, order, order, y, tracker), order)

    def test_deflection_carry_and_own_goal_are_distinct(self):
        def sample_result(ours=False, return_tick=None, velocity=-1.0, separation=2.0):
            n = 40
            active = np.ones(n, bool)
            off = np.zeros(n, bool)
            first = off.copy()
            first[1] = True
            other = off.copy()
            if return_tick is not None:
                other[return_tick] = True
            result = gesture.targets(
                active if ours else off,
                other,
                first,
                off,
                first,
                off,
                active * 5,
                active * velocity,
                active * 10,
                active * separation,
                active * 0.24,
                np.zeros((n, 6)),
            )
            return dict(zip(gesture.MEASURES, result))

        self.assertEqual(sample_result()["safeLoose"], 1)
        self.assertEqual(sample_result(True)["safeLoose"], 0)
        self.assertEqual(sample_result(True)["ourCarry"], 1)
        self.assertEqual(sample_result(return_tick=10)["first"], 0)
        self.assertEqual(sample_result(return_tick=28)["safeLoose"], 0)
        self.assertEqual(sample_result(return_tick=28)["first"], 1)
        self.assertEqual(sample_result(velocity=9.0)["safeLoose"], 0)
        self.assertEqual(sample_result(separation=0.7)["safeLoose"], 0)

    def test_no_absolute_location_or_game_keys_and_neutral_baseline(self):
        o, prior, order, model = case()
        y = np.zeros((1, 21), "f")
        enemy = np.zeros((1, 4), "f")
        x, m = tip.inputs(o, prior, order, y, enemy, 1, model, "cpu")
        o[:, [0, 1, 11, 12]] += 12.0
        again, options = tip.inputs(o, prior, order, y, enemy, 1, model, "cpu")
        torch.testing.assert_close(again, x)
        torch.testing.assert_close(options, m)
        self.assertTrue(m.isfinite().all())
        net = tip.Edge(x.shape[-1], m.shape[-1], width=16)
        a = tip.rank([net], x, m)
        self.assertEqual(a[0, 0].item(), 0)
        self.assertEqual(a.shape[1], len(gesture.ACTIONS))
        self.assertFalse(torch.equal(m[:, 1], m[:, 5]))

    def test_grip_prior_is_additional_information_only(self):
        o, old, order, forward = case()
        y = np.zeros((1, 21), "f")
        tracker = SimpleNamespace(n=3, blade=np.zeros((1, 4), "f"))
        trail = [(0, 0, 1, 1)] * 4
        z = settle.context(o, old, order, y, tracker, trail)[None]
        t = retain.inputs(
            o,
            old,
            order[:, None],
            y,
            tracker.blade,
            np.array([2]),
            np.asarray(trail).reshape(1, -1),
            forward,
            "cpu",
        )
        n = t.shape[-1]
        prior = (retain.Prior(n, 16).eval(), torch.zeros(n), torch.ones(n))
        a, b = secure.features(z, forward, "cpu")
        c, d = secure.features(z, forward, "cpu", prior)
        torch.testing.assert_close(a, c)
        self.assertEqual(d.shape[-1] - b.shape[-1], 2 * len(retain.TASKS))
        self.assertTrue(d.isfinite().all())
        self.assertEqual(d.shape[1], len(settle.STEPS))

    def test_regularisation_cannot_turn_zero_effect_into_advantage(self):
        scores = np.zeros((3, len(gesture.ACTIONS)), "f")
        scores[:, 1] = 5
        labels = np.zeros((*scores.shape, len(gesture.FIELDS)), "f")
        labels[:, 1, gesture.FIELDS.index("first")] = 1
        v, g, *_ = tip.truth(labels, np.ones(3, bool))
        report = tip.check(scores, np.ones(3, bool), labels, v, g, 0.2)
        self.assertGreater(report["value"], 0)
        self.assertFalse(report["enable"])
