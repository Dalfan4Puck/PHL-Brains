"""Recovering possession and surviving the next challenge in opposed training."""

import unittest

try:
    import torch
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy and torch") from exc
from research.duel import rally, spar
from tests.test_wrist_choices import start
from research.mentor import student


class Control(unittest.TestCase):
    def test_hand_coordinate_and_never_observe_rival_input(self):
        o, b, u = start()
        x = spar.handed(o, o, o, b, u, u)
        copy = o.copy()
        copy[:, 0:2] = 902
        copy[:, 11:13] = -2
        copy[:, 92:] = 3
        np.testing.assert_array_equal(x, spar.handed(copy, copy, copy, b, u, u))
        z = copy.copy()
        z[0, 86] += 0.5
        self.assertFalse(np.array_equal(x, spar.handed(z, z, z, b, u, u)))
        self.assertEqual(x.shape, (spar.INPUT,))

    def test_identical_at_the_start(self):
        o, b, u = start()
        bot = spar.Player(spar.Policy())
        for k in range(26):
            m = u.copy()
            bot.skate(o, o, o, b, u, m)
            w, done = bot.reach(o, u, m)
            self.assertFalse(done)
            np.testing.assert_array_equal(w, u)
            self.assertEqual(bot.output, [0] * 4)

    def test_drive_keeps_the_original_winner_or_abstains(self):
        class Rival:
            def decide(self, x, allowed):
                self.mask = allowed
                scores = torch.zeros(1, sum(spar.SIZES))
                scores[0, self.pick] = 1
                return scores

        net = Rival()
        o, b, u = start()
        for choice in (1, 5, 10):
            net.pick = choice
            bot = spar.Player(net, mode="drive")
            actual = u.copy()
            bot.skate(o, o, o, b, u, actual)
            self.assertEqual(net.mask, [True, True, True])
            expected = u.copy()
            if choice == 5:
                expected[0, 1:5] = spar.DRIVE[1]
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse(bot.reach(o, u, actual)[1])
        with self.assertRaises(ValueError):
            spar.Player(spar.Policy(), mode="drive")
        with self.assertRaises(ValueError):
            spar.Player(net, np.random.default_rng(8), mode="drive")
        cfg = dict(inputs=spar.INPUT, stride=spar.SPAN, sizes=list(spar.SIZES), mode="drive")
        for alg in ("breakup-1", "rejoin-1", None):
            with self.assertRaises(ValueError):
                spar.read({}, dict(cfg, algorithm=alg))

    def test_interrupt_no_stale_turn(self):
        o, b, u = start()
        net = spar.Policy()
        with torch.no_grad():
            net.choice.bias[1] = 8
            net.choice.bias[-3] = 8
        bot = spar.Player(net)
        state = b.copy()
        state[0, :3] = [0, 0, 1]
        before = u.copy()
        m = u.copy()
        bot.skate(o, o, o, state, before, m)
        self.assertEqual(m[0, 0], -1)
        self.assertEqual(bot.last, 0)
        x, ok = bot.reach(o, before, m)
        self.assertTrue(ok)
        self.assertGreater(x[0, 7], m[0, 7])
        self.assertTrue((abs(x[0, 5:] - before[0, 5:]) <= student.LIMIT + 0.0001).all())
        with torch.no_grad():
            net.choice.bias.fill_(0)
        m = u.copy()
        bot.skate(o, o, o, state, before, m)
        self.assertEqual(m[0, 0], -1)
        state[0, :3] = [0, 1, 0]
        m = u.copy()
        bot.skate(o, o, o, state, before, m)
        self.assertEqual(bot.last, 2)
        np.testing.assert_array_equal(m, u)
        bot.reset()
        self.assertEqual(bot.time, 0)

    def test_fallen_or_out_of_reach(self):
        o, b, u = start()
        bot = spar.Player(spar.Policy(), np.random.default_rng(45))
        o[0, 9] = 1
        bot.skate(o, o, o, b, u, u.copy())
        self.assertEqual(len(bot.log), 0)
        o[0, 9] = 0
        o[0, 29] = 4.5
        bot.skate(o, o, o, b, u, u.copy())
        self.assertEqual(bot.log[-1][-1], [True, True, False])
        self.assertFalse(bot.reach(o, u, u)[1])


class Moments(unittest.TestCase):
    def test_three_seconds_do_not_borrow_future_returns(self):
        np.testing.assert_array_equal(
            rally.duration(np.array([True, True, False, False, True])), [1, 2, 0, 0, 1]
        )
        a = np.array([1.0, 2.0, -1.0, -2.0])
        result = rally.expected(a, np.full(4, 0.5), np.array([0, 1, 0, 1]), np.zeros(4), 1.0)
        np.testing.assert_array_equal(result, [2.0, 2.0, -2.0, -2.0])

    def test_real_clock(self):
        row = [(k, spar.empty(), spar.prior(), [0, 0, 0], [True, True, True]) for k in (0, 2, 4)]
        x, s, a, m, rew, discount, end = rally.trajectory(
            row, np.ones(17), np.array([0, 3, 7, 10, 13, 17]), 0.91
        )
        np.testing.assert_array_equal(rew, [7, 6, 4])
        np.testing.assert_array_equal(end, [0, 0, 1])
        self.assertTrue(discount[0] < discount[1] < discount[2])

    def test_reject_assessment(self):
        with self.assertRaises(ValueError):
            rally.index({"game": np.array([1, 2, 8, 103])}, False)
        np.testing.assert_array_equal(rally.index({"game": np.array([1, 2, 7, 14])}, True), [2, 3])

    def test_only_chosen_heads_receive_credit(self):
        logits = torch.zeros(2, sum(spar.SIZES), requires_grad=True)
        action = torch.tensor([[1, 2, 3], [1, 3, 4]])
        mask = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        p, h = rally.likelihood(logits, action, mask)
        p.sum().backward()
        split = sum(spar.SIZES[:-1])
        self.assertTrue((logits.grad[0, split:] == 0).all())
        self.assertTrue((logits.grad[1, :split] == 0).all())
        self.assertFalse((logits.grad[0, :split] == 0).any())
        self.assertTrue(h[0] > h[1])

    def test_repeatable_sampling(self):
        self.assertEqual(spar.take(spar.prior()), [0, 0, 0])
        a = np.random.default_rng(8943)
        b = np.random.default_rng(8943)
        for i in range(10):
            self.assertEqual(spar.take(spar.prior(), a), spar.take(spar.prior(), b))
