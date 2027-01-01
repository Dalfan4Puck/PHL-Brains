"""Test the player without the physics host or any recorded inputs."""

import unittest

import numpy as np

from research.duel import (
    continuity,
    crossing,
    deflect,
    glide,
    motion,
    native,
    remember as r,
    returnstroke,
    tipcast,
)


class Contest(unittest.TestCase):
    def test_trust_the_read_without_requiring_certainty(self):
        np.testing.assert_array_equal(
            r.role(np.array([[0.24, 0.41, 0.35], [0.10, 0.35, 0.55]])),
            ["carrier", "defender"],
        )
        for bad in ([-0.1, 0.6, 0.5], [1, 1, 0], [0.5, 0.5], [np.nan, 0.4, 0.6]):
            with self.assertRaisesRegex(ValueError, "ownership"):
                r.role(np.array([bad]))

    def test_urgent_is_not_a_free_pass_to_send_it_away(self):
        def i(name):
            return 12 + r.COLUMNS.index(name)

        pred = np.zeros((3, 4, deflect.N, 12 + len(r.COLUMNS)), "f")
        urgent = np.array([False, True, True, True])
        ok = np.ones((4, deflect.N), bool)
        # A safe moving recovery, a hard clearance, and a dangerous push.
        pred[:, :, 1, i("margin")] = 0.5
        pred[:, :, 1, i("moving")] = 0.5
        pred[:, :, 2, i("clear")] = 1
        pred[:, :, 2, i("away")] = 1
        pred[:, :, 3, i("rush")] = 1
        pred[:, :, 3, i("bad")] = 1
        ok[2, 2] = False
        pred[:, 3, 1, i("margin")] = 0
        pred[:, 3, 1, i("moving")] = 0
        pred[:, 3, 2, i("clear")] = 0
        idx, gain = r.rank(pred, ok, urgent, 0.108, 0.63)
        np.testing.assert_array_equal(idx, [1, 2, 1, 0])
        self.assertGreater(gain[1], gain[0])
        ok[0, 0] = False
        with self.assertRaisesRegex(ValueError, "choice"):
            r.rank(pred, ok, urgent, 0.108, 0.63)

    def test_late_control_requires_our_own_recovery(self):
        old = dict(
            ga=0,
            gf=0,
            danger=2,
            reversals=2,
            lateMargin=8,
            lateRival=5,
            beatenClear=1,
            moving=1.1,
            race=2,
            away=3,
        )
        # Less opposition control by itself is insufficient.
        alt = {**old, "lateMargin": 9, "lateRival": 4, "moving": 1.2}
        row = dict(changed=10, original=old, repeat=old, chosen=alt)
        self.assertFalse(r.passed(row, "defender"))
        self.assertTrue(r.passed(row, "carrier"))
        alt["beatenClear"] = 2
        alt["race"] = 3
        self.assertTrue(r.passed(row, "defender"))
        self.assertFalse(r.passed(row, "carrier"))
        alt["race"] = 1
        row["repeat"] = {**old, "reversals": 1}
        self.assertFalse(r.passed(row, "defender"))
        self.assertFalse(r.passed(row, "carrier"))
        alt["reversals"] = 1
        alt["ga"] = 1
        self.assertFalse(r.passed(row, "defender"))

    def test_summary_does_not_invent_a_hold_after_a_goal(self):
        s = np.zeros((2, deflect.N + 1, len(glide.FIELDS)), "f")
        s[:, :, glide.FIELDS.index("last")] = 40
        s[:, 1, glide.FIELDS.index("last")] = 10
        s[:, 1, glide.FIELDS.index("ended")] = [1, -1]
        for field in ("own", "bad", "clear"):
            s[:, 1, glide.FIELDS.index(field)] = 1
        t = r.table(s, np.ones(2, int), np.array([True, False]), np.zeros((2, 3, 12), bool))
        self.assertEqual(t["chosen"]["gf"], 1)
        self.assertEqual(t["chosen"]["ga"], 1)
        self.assertEqual(t["chosen"]["own"], 0.2)
        self.assertEqual(t["chosen"]["danger"], 20)
        self.assertEqual(t["chosen"]["beatenClear"], 1)
        self.assertEqual(t["chosen"]["clear"], 2)
        self.assertEqual(t["repeat"]["clear"], 0)


class Past(unittest.TestCase):
    def test_same_clock_during_fit_and_play(self):
        n = 3
        o = np.zeros((n, 92), "f")
        o[:, 10] = 1
        o[:, 14] = 1
        state = np.zeros((n, 21), "f")
        state[:, 1] = 1
        old = np.zeros((n, 3), "f")
        ask = np.zeros((n, 8), "f")
        net = motion.Motion(65, 15, 16).eval()
        response = net, tuple(np.full(size, v, "f") for size in (65, 15, (3, 6)) for v in (0, 1)), {}
        width = tipcast.signals(o, o, o).shape[-1]
        other = tipcast.Forecast(width, 16).eval(), np.zeros(width, "f"), np.ones(width, "f")
        phase = np.arange(n)

        def encode(ids, clock):
            obs = o[ids]
            return crossing.encode(
                obs, obs, obs, state[ids], old[ids], old[ids], ask[ids], response, other, phase=clock
            )

        batch = encode(slice(None), phase)
        for j in range(n):
            ind = encode([j], phase[[j]])
            for x, y in zip(batch, ind, strict=True):
                np.testing.assert_allclose(x[[j]], y, rtol=1e-5, atol=1e-5)
        self.assertFalse(np.array_equal(batch[0][0], batch[0][1]))
        with self.assertRaisesRegex(ValueError, "phase"):
            encode([0], np.array([3]))

    def test_smooth_handoff_and_no_reversal_after_whistle(self):
        n = 3
        q = dict(
            tick=np.array([6, 7, 8]),
            raw=np.zeros((n, 92), "f"),
            prior=np.zeros((n, 3), "f"),
            seat=np.array([0, 1, 0]),
            keys=np.zeros((n, native.HORIZON, 2, 8), "f"),
        )
        q["keys"][:, 4, :, 7] = 9
        q["raw"][:, 10] = 1
        q["previous"] = q["prior"].copy()
        commands = continuity.orders(q, 0)
        mask = crossing.feasible(q["previous"][:1], q["prior"][:1], commands[None, :, :3])
        index = np.flatnonzero(mask[0])[1]
        q["chosen"] = np.full(n, index)
        np.testing.assert_array_equal(commands[index], returnstroke.orders(q, 0)[2])
        scores = np.zeros((n, deflect.N + 1, len(glide.FIELDS)), "f")
        scores[:, :, glide.FIELDS.index("last")] = 40
        scores[2, :, glide.FIELDS.index("last")] = 10
        snap = r.choices(q, q["previous"], q["chosen"], scores)
        np.testing.assert_array_equal(snap.sum(2), [[1, 0, 1], [1, 0, 1], [0, 0, 0]])

    def test_phase_counter_resets_in_each_new_shift(self):
        def decide(*a):
            phases.append(a[-1])
            return 0, 0.0, None

        phases = []
        player = r.Active(("carrier",), decide)
        obs = np.zeros((1, 92), "f")
        state = np.array([[0, 0.9, 0.1]])
        order = np.zeros((1, 8), "f")
        for _ in range(2):
            player.reset()
            for _ in range(8):
                player.act(obs, obs, obs, state, order, order)
        self.assertEqual(phases, [0, 2, 1] * 2)

    def test_never_export_diagnostic(self):
        with self.assertRaisesRegex(ValueError, "Unqualified"):
            r.reader({}, dict(lesson="fresh"), None, None)
