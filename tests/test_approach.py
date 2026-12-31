"""The skating and wrist choices use the same limits in practice and matches."""

import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Need NumPy") from exc
try:
    import torch
except ImportError:
    torch = None


class Fixtures(unittest.TestCase):
    def test_rematch_requires_both_seats_and_clearance(self):
        from research.duel import recount

        rows = {}
        n = 0
        for game in [*range(8, 41, 8), *range(41, 49)]:
            for q in range(9):
                kind = "close" if n < 39 else "facing" if n < 80 else "trailing"
                for slot, name in ((0, "red"), (5, "blue")):
                    entry = dict(
                        players=["six", recount.POISED],
                        seconds=6,
                        index=n,
                        carrier=slot,
                        seed=721700 + 4 * n + 2 * (slot // 5),
                        opening=f"1v1-G{game:03d}-{600 + 285 * q}",
                        kind=kind,
                    )
                    rows[f"{n:04d}-{name}"] = dict(initial=str(n), meta=entry)
                n += 1
        recount.check_set(rows, "roundB")
        with self.assertRaises(ValueError):
            recount.check_set(rows, "roundA")
        for c in ("red", "blue"):
            rows["0001-" + c]["meta"]["opening"] = "1v1-G008-884"
        with self.assertRaises(ValueError):
            recount.check_set(rows, "roundB")


@unittest.skipIf(torch is None, "Need PyTorch")
class Decisions(unittest.TestCase):
    def scene(self):
        o = np.zeros((1, 152), "f")
        o[0, [10, 14, 16, 17, 25, 29, 34, 81, 82, 94]] = [1, 1, 3, 3, 2.1, 0.9, -36, 3.6, 3.6, 120]
        return o

    def test_ranker_role_and_cooldown(self):
        from research.duel import physical
        from research.mentor import student

        class Pick:
            def __call__(self, z):
                scores = torch.zeros((1, len(physical.STEPS)))
                scores[0, 1] = 9
                return scores, None

        obs = self.scene()
        current = np.zeros((1, 8), "f")
        prior = current.copy()
        current[0, 6:8] = [11.4, -16.7]
        bel = np.zeros((1, 21), "f")
        bel[:, [1, 10, 6]] = 1
        bundle = (
            [Pick()] * 5,
            np.zeros(109, "f"),
            np.ones(109, "f"),
            dict(enabled=[True, False], gain=0.84, limit=0.23),
        )

        def act(state):
            return physical.apply(bundle, obs, prior, current, bel, state)

        changed, state, record = act(None)
        self.assertEqual(record[0], 1)
        self.assertGreater(record[-1], 0)
        self.assertEqual(state, (1, 2))
        self.assertTrue((abs(changed[0, 5:]) <= student.LIMIT).all())
        np.testing.assert_array_equal(changed[:, :5], current[:, :5])
        np.testing.assert_array_equal(act(state)[0], current)
        bel[0, 1] = 0
        bel[0, 2] = 1
        always, wait, info = act(state)
        np.testing.assert_array_equal(always, current)
        self.assertIsNone(wait)
        self.assertEqual(info[-1], 0)

    def test_pressing_stops_on_control(self):
        from research.duel import entry

        o = self.scene()
        belief = np.zeros((1, 21), "f")
        belief[:, 2] = 1
        for hand in (1, -1):
            p = entry.Attempt(lambda a: (1, 0.4))
            cmd = np.zeros((4, 8), "f")
            o[0, 10] = hand

            def decide():
                p.act(o, belief, np.zeros((1, 141), "f"), cmd)

            decide()
            self.assertEqual(cmd[0, 0], -hand)
            self.assertFalse(cmd[1:].any())
            self.assertFalse(cmd[0, 5:].any())
            self.assertEqual(p.changes, 1)
            belief[0, 1:3] = [0.8, 0.2]
            cmd.fill(0)
            decide()
            self.assertFalse(cmd.any())
            self.assertEqual(p.active, 0)
            p.reset()
            self.assertIsNone(p.first)
            belief[0, 1:3] = [0.0, 1.0]
            for _ in range(entry.LENGTH):
                decide()
            cmd.fill(0)
            decide()
            self.assertFalse(cmd.any())

    def test_delayed_view_is_sufficient_for_every_candidate(self):
        from research.duel import entry, angle, actor, stride

        o = self.scene()
        belief = np.zeros((1, 21), "f")
        belief[:, 2] = 1
        order = np.zeros((4, 8), "f")

        def compute():
            frame = actor.scene(o, o, o, belief, order[:1])
            return entry.features(o, belief, frame, order)

        x = compute()
        self.assertEqual(x.shape, (210,))
        o[0, [0, 1, 11, 12, 151]] = 12
        np.testing.assert_array_equal(x, compute())
        o[0, 80] = 1
        self.assertFalse(np.array_equal(x, compute()))
        model = stride.Stride().eval()
        with torch.inference_mode():
            z = angle.project(torch.from_numpy(x[None]), model)
        self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(z.shape[:2], (1, len(entry.STEPS)))
        self.assertGreater(float((z[0, 1] - z[0, 3]).abs().max()), 0)
        self.assertFalse(bool((entry.STEPS[:, 2] * entry.STEPS[:, 3]).any()))

    def test_discard_the_whole_inconsistent_start(self):
        from research.duel import angle, scrimmage, entry

        fields = scrimmage.FIELDS_OUT
        y = np.zeros((5, len(entry.STEPS) + 1, len(fields)), "f")
        y[1, -1, fields.index("clean")] = 1
        y[2, 0, fields.index("own")] = 0.3
        y[3, 1, fields.index("clean")] = 1
        y[4, -1, fields.index("goal")] = -1
        np.testing.assert_array_equal(angle.reliable(y), [True, False, False, True, False])
        y[0, 1, fields.index("direct")] = 1
        y[0, 2, fields.index("lateClear")] = 1
        y[0, 3, fields.index("breakaway")] = 1
        y[0, 4, fields.index("clean")] = 1
        z = angle.utility(y[0])
        self.assertGreater(z[4], z[1])
        self.assertGreater(z[2], z[0])
        self.assertGreater(z[0], z[3])

    def test_carry_cancels_on_turnover_and_has_no_access_to_an_event_sensor(self):
        from research.duel import entry, actor

        o = self.scene()
        b = np.zeros((1, 21), "f")
        c = np.zeros((4, 8), "f")
        hand = np.array([1.0, -3.0, -10.0])
        c[0, 5:] = hand
        challenge = entry.Attempt(lambda k: (1, 1))
        player = entry.Attempt(lambda k: (3, 1), carrying=True)
        b[0, 1] = 0.88

        def decide():
            frame = actor.scene(o, o, o, b, c[:1])
            c[0, :5] = 0
            for r in (challenge, player):
                r.act(o, b, frame, c)
            np.testing.assert_array_equal(hand, c[0, 5:])

        decide()
        self.assertEqual(player.output[0], 3)
        self.assertIsNone(challenge.first)
        b[0, 1:3] = [0, 0.89]
        decide()
        self.assertEqual(player.active, 0)
        self.assertEqual(challenge.output[0], 1)
        challenge.reset()
        player.reset()
        b[0, 1:3] = [0.91, 0]
        o[0, 81:83] = 12
        decide()
        self.assertIsNone(player.first)
        self.assertFalse(c[0, :5].any())

    def test_escape_requires_unbroken_possession_and_actual_separation(self):
        from research.duel import outlet

        keep, fast = [np.ones(75, bool) for _ in range(2)]
        tight = np.arange(75) < 50
        pin = np.zeros_like(keep)

        def report():
            return outlet.labels(keep, tight, fast, pin)

        self.assertEqual(report(), (75, True))
        fast[-1] = False
        self.assertFalse(report()[1])
        fast[-1] = True
        pin[-5] = True
        self.assertFalse(report()[1])
        pin[:] = False
        keep[49] = False
        self.assertEqual(report(), (49, False))
        keep[:] = True
        tight[:] = False
        self.assertFalse(report()[1])

    def test_opponent_blade_changes_the_carriers_estimate(self):
        from research.duel import angle, entry, actor, stride, outlet

        o = self.scene()
        b = np.zeros((1, 21), "f")
        b[0, 1] = 1
        c = np.zeros((4, 8), "f")
        model = stride.Stride().eval()

        @torch.inference_mode()
        def estimate(early):
            x = entry.features(o, b, actor.scene(o, o, early, b, c[:1]), c)
            t = torch.from_numpy(x[None])
            q = angle.project(t, model)
            z = outlet.geometry(t, q)
            self.assertTrue(torch.isfinite(z).all())
            self.assertEqual(z.shape[:2], (1, len(entry.STEPS)))
            return z[:, :, q.shape[-1] :]

        o[0, 86:88] = [0.6, 3.5]
        a = estimate(o)
        old = o.copy()
        old[0, 86] += 0.35
        self.assertFalse(torch.equal(a, estimate(old)))
        o[0, 86] -= 0.7
        self.assertFalse(torch.equal(a, estimate(o)))

    def test_carrier_labels_reject_scattering_and_scrums(self):
        from research.duel import outlet, angle, entry

        y = np.zeros((4, len(entry.STEPS) + 1, len(outlet.FIELDS)), "f")
        for i, name in enumerate(("escape", "lost", "kept", "taken")):
            y[i, -1, outlet.FIELDS.index(name)] = 1
        self.assertFalse(angle.reliable(y).any())
        gain = outlet.utility(y)
        self.assertGreater(gain[0, -1], 0)
        self.assertLess(gain[1, -1], 0)
        self.assertGreater(gain[2, -1], 0)
        self.assertLess(gain[3, -1], 0)
