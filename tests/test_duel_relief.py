"""Emergency training can observe physics outcomes. A live player cannot."""

from types import SimpleNamespace
import unittest
import json

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and torch") from exc

from research.duel import backpressure, overlap, rake, relief, together
from research.mentor import student


class Stop(unittest.TestCase):
    def attempt(
        self,
        *,
        at=10,
        n=110,
        runs=9,
        ours=0,
        return_at=None,
        gap=2.0,
        own_goal=False,
        check=True,
        danger=False,
        lead=True,
        body=False,
        untied=0,
    ):
        t = np.arange(n)
        prior = (t >= at - runs) & (t < at)
        foe = prior | (t >= (n if return_at is None else return_at))
        mine = (t >= at) & (t < at + ours)
        touch = (t == at) & check
        blocked = (t == at) & body
        forward = np.where(t >= at, 2 if danger else 0, -1)
        depth = np.where(t >= at, 10 + untied, 10)
        beaten = np.full(n, lead)
        q = relief.observe(
            foe,
            mine,
            touch,
            blocked,
            depth,
            forward,
            beaten,
            np.ones(n, bool),
            np.full(n, gap),
            10,
            own_goal,
        )
        return SimpleNamespace(**dict(zip(relief.EXTRA, q, strict=True)))

    def test_deny_is_not_automatically_a_recovery(self):
        q = self.attempt()
        self.assertTrue(q.clearedFull and q.deniedFull)
        self.assertFalse(q.wonFull or q.delayedFull)
        self.assertEqual(q.denialTicks, 100)
        self.assertEqual(q.firstStop, 0)
        q = self.attempt(ours=50)
        self.assertTrue(q.wonFull and not q.clearedFull and not q.delayedFull)
        self.assertTrue(self.attempt(ours=49).clearedFull)

    def test_no_credit_for_return_or_censored_window(self):
        for q in (self.attempt(n=109), self.attempt(return_at=109), self.attempt(own_goal=True)):
            self.assertFalse(q.deniedFull or q.clearedFull)
        self.assertTrue(self.attempt(n=111, return_at=110).deniedFull)
        self.assertFalse(self.attempt(return_at=24).earlyHit)

    def test_need_real_trailing_hit(self):
        for kw in [
            dict(runs=7),
            dict(body=True),
            dict(check=False),
            dict(lead=False),
            dict(at=45, n=160),
        ]:
            self.assertFalse(self.attempt(**kw).earlyHit)

    def test_no_clearance_towards_the_net_or_near_the_blade(self):
        for kw in [dict(danger=True), dict(gap=1.4), dict(untied=-0.1)]:
            q = self.attempt(**kw)
            self.assertTrue(q.delayedFull and not q.clearedFull)


class Practice(unittest.TestCase):
    def test_shift_is_a_rigid_translation_of_the_defender(self):
        people = np.arange(34 * 10 * 29, dtype="i4").reshape(34, 10, 29)
        target = people.copy()
        extra = np.array([301, -932], "i4")
        moved = backpressure.shift(people, 5, extra)
        expected = np.zeros_like(people)
        expected[:, 5, [0, 1, 7, 9]] = np.tile(extra, 2)
        np.testing.assert_array_equal(moved - target, expected)
        np.testing.assert_array_equal(people, target)
        with self.assertRaises(ValueError):
            backpressure.shift(people, 9, extra)

    def test_reach_mask_excludes_own_goalie_and_a_fast_escape(self):
        p = np.array([[0, 0.08, 0, 0, 0, 6.0]])
        a = np.zeros((1, 10, 13))
        a[:, :, 7:10] = 50
        a[:, 0, 7:10] = [0.2, 0.08, 0]
        a[:, 0, 3] = 6.0
        a[:, 5, 7:10] = [0.61, 0.08, -0.6]
        a[:, 5, :4] = [1.0, -1.0, 0.0, 7.0]
        a[:, 5, 12] = 7.0
        a[:, 9, 7:10] = [0.48, 0.08, 0.0]
        ok, i, j, k = overlap.approach(p, a)
        self.assertEqual((bool(ok[0]), int(i[0]), int(j[0]), int(k[0])), (True, 0, 5, 0))
        a[:, 5, 7:10] = [0.61, 0.08, -2.8]
        self.assertFalse(overlap.approach(p, a)[0].any())


class Motion(unittest.TestCase):
    def inputs(self, hand):
        o = np.zeros((1, 152), "f")
        o[0, [10, 14, 16, 17, 18, 20, 25, 26, 29, 34, 81, 82, 85, 87]] = [
            hand,
            1,
            1.7,
            1.7,
            0.08,
            5.0,
            1.4,
            0.08,
            0.31,
            17,
            0.8,
            0.82,
            5.0,
            1.2,
        ]
        belief = np.zeros((1, 21), "f")
        belief[0, 2] = 0.84
        prior = np.zeros((1, 8), "f")
        prior[0, 5:8] = [hand, 42, hand * 3]
        request = prior.copy()
        request[0, :5] = [0, 1, 1, 0, 0]
        return o, belief, prior, request

    def test_carry_direction_turns_and_mirrors(self):
        o = self.inputs(1)[0]
        changed = o.copy()
        changed[0, 13:15] = [1.0, 0.0]
        d = np.array([[0.0, 1.0], [1.0, 0.0]], "f")
        q = rake.carried_direction(o, changed, d)
        np.testing.assert_array_equal(q, [[1.0, 0.0], [0.0, -1.0]])
        changed[0, 10] = -1
        np.testing.assert_array_equal(rake.carried_direction(o, changed, d), -q)

    def test_legal_inputs_and_relinquish_after_recovery(self):
        for hand in (1, -1):
            o, belief, prior, request = self.inputs(hand)
            self.assertTrue(rake.opening(o, belief))
            grid = rake.choices(prior, request, hand)
            np.testing.assert_array_equal(grid[0], request[0])
            self.assertTrue(np.all(grid[:, :5] == request[:, :5]))
            self.assertTrue(np.all(abs(grid[:, 5:] - prior[:, 5:]) <= student.LIMIT + 1e-5))
            sensor = SimpleNamespace()

            def net(x, u):
                return torch.zeros((len(x), 3, 6), dtype=x.dtype)

            sensor.forward = (net, (np.float32(0), np.float32(1)) * 3, None)
            for cls in (rake.Follow, rake.Sweep):
                s = cls(sensor.forward, lambda x, k: (2, 1), once=True)
                belief[0, 1] = 0
                for _ in range(s.earliest):
                    self.assertIs(s.act(o, o, o, belief, prior, request), request)
                changed = s.act(o, o, o, belief, prior, request)
                self.assertEqual(s.first.step, s.earliest)
                self.assertEqual(s.first.keys.shape[0], rake.N)
                self.assertTrue(np.isfinite(s.first.state).all())
                s.act(o, o, o, belief, changed, request)
                belief[0, 1] = 1
                self.assertIs(s.act(o, o, o, belief, prior, request), request)
                self.assertEqual(s.left, 0)

    def test_acceleration_budget_preserves_the_ordinary_choice_and_roll(self):
        for hand in (-1, 1):
            o, belief, prior, request = self.inputs(hand)
            speed = np.array([8.0, -12.5 * hand], "f")
            raw = rake.choices(prior, request, hand)
            result = rake.bounded(prior, raw, speed)
            np.testing.assert_array_equal(result[0], request[0])
            np.testing.assert_array_equal(result[:, :6], raw[:, :6])
            new = result[1:, 6:8] - prior[0, 6:8]
            acceleration = (new - speed) / student.LIMIT[1:]
            self.assertLessEqual(np.linalg.norm(acceleration, axis=1).max(), 0.70001)
            self.assertTrue((abs(new) <= student.LIMIT[1:] + 0.00001).all())
            self.assertTrue((result != raw).any())
            self.assertTrue((result[:, 5:] >= student.LO).all())
            self.assertTrue((result[:, 5:] <= student.HI).all())

    def test_new_moves_remain_inside_legal_angles_at_a_hard_limit(self):
        _, _, prior, request = self.inputs(1)
        prior[:, 5:] = student.HI
        raw = rake.choices(prior, request, 1)
        result = rake.bounded(prior, raw, student.LIMIT[1:])
        self.assertTrue((result[:, 5:] <= student.HI).all())
        with self.assertRaises(ValueError):
            rake.bounded(prior, raw, np.array([0.0, np.nan], "f"))

    def test_no_extra_command_after_recovery_or_on_declining(self):
        o, b, prior, request = self.inputs(1)

        def net(x, u):
            return torch.zeros((len(x), 3, 6), dtype=x.dtype)

        for key in [0, 2]:
            s = rake.SmoothFollow(
                (net, (np.float32(0), np.float32(1)) * 3, None), lambda x, k: (key, 0.5), once=True
            )
            b[0, 1] = 0.0
            s.act(o, o, o, b, prior, request)
            p = prior.copy()
            p[0, 6:] += np.array([2.0, 4.0])
            changed = s.act(o, o, o, b, p, request)
            np.testing.assert_array_equal(s.velocity, [2.0, 4.0])
            np.testing.assert_array_equal(changed[0], s.first.aims[key])
            if key == 0:
                self.assertIs(changed, request)
            b[0, 1] = 0.95
            self.assertIs(s.act(o, o, o, b, changed, request), request)
            s.reset()
            self.assertIsNone(s.before)
            self.assertIsNone(s.velocity)

    def test_no_swing_on_a_routine_backcheck(self):
        o, belief, _, _ = self.inputs(1)
        for ix, value in [(9, 1), (17, 5), (18, 1), (85, -2), (82, 9), (29, 3)]:
            temp = o.copy()
            temp[0, ix] = value
            self.assertFalse(rake.opening(temp, belief))


class Equipment(unittest.TestCase):
    @staticmethod
    def card(**values):
        return np.frombuffer(json.dumps(values).encode(), "u1")

    def test_common_brain_must_match(self):
        base = dict(settings=self.card(format=1), mu=np.ones(2, "f"))
        arm = {
            "settings": self.card(format=1, lane={"parent": "abc"}),
            "mu": np.ones(2, "f"),
            "lane.a": np.ones(2, "f"),
        }
        part = together.combine(base, "lane", arm, "abc")
        self.assertIn("lane.a", part)
        self.assertNotIn("lane.a", base)
        for source in [
            dict(arm, mu=np.zeros(2, "f")),
            dict(arm, foreign=np.ones(2)),
            dict(arm, settings=self.card(format=2, lane={"parent": "abc"})),
        ]:
            with self.assertRaises(ValueError):
                together.combine(base, "lane", source, "abc")
        with self.assertRaises(ValueError):
            together.combine(base, "lane", arm, "different")
        with self.assertRaises(ValueError):
            together.combine(part, "lane", arm, "abc")
