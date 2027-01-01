"""No human or evaluation recordings are needed to check the temporal policy."""

from pathlib import Path
import tempfile
import unittest
import numpy as np

from research.duel import (
    available as a,
    crossing as c,
    data,
    deflect as d,
    motion,
    strikepath,
    tipcast,
    trajectory,
)


class Past(unittest.TestCase):
    def test_history_join_only_uses_our_past(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "first.npz"
            obs = np.zeros((10, 152), "f")
            obs[:, 10] = 1
            obs[:, 19] = np.arange(10)
            ctrl = np.zeros((10, 3, 8), "f")
            ctrl[:, 2, 6] = np.arange(10)
            file = dict(
                obs=obs,
                ctrl=ctrl,
                cuts=np.array([0, 5, 10]),
                coord=np.array([[2, 7, 0], [2, 7, 5]]),
                disk=np.zeros((5, 14)),
            )
            np.savez(p, **file)
            q = dict(
                tick=np.array([1, 3]),
                route=file["coord"],
                raw=obs[[1, 8]],
                disk=file["disk"][[1, 3]],
                prior=ctrl[[0, 7], 2, 5:],
                keys=np.zeros((2, 12, 2, 8), "f"),
                seat=[0, 1],
            )
            q["keys"][0, 0, 0] = ctrl[1, 2]
            q["keys"][1, 0, 1] = ctrl[8, 2]
            last, past = a.connect(q, [p])
            self.assertEqual(last[1, 1], 6)
            np.testing.assert_array_equal(data.expand(past)[:, :, 19], [[0, 0], [7, 5]])
            different = Path(tmp) / "second.npz"
            obs[9, 19] = 101
            np.savez(different, **file)
            np.testing.assert_array_equal(a.connect(q, [p, different])[1], past)
            obs[7, 19] = 110
            np.savez(different, **file)
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                a.connect(q, [p, different])
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                a.connect(q, [])

    def test_improvement_over_both_repeats_and_safe(self):
        y = np.zeros((2, d.N + 1, len(d.FIELDS)), "f")
        y[:, :, d.FIELDS.index("last")] = 40
        y[:, 1:5, d.FIELDS.index("own")] = 0.25
        y[:, 2, d.FIELDS.index("bad")] = 0.1
        y[:, 3, d.FIELDS.index("ended")] = -1
        y[:, 4, d.FIELDS.index("last")] = 38
        y[1, -1, d.FIELDS.index("own")] = 0.15
        choices = a.opportunity(y)
        np.testing.assert_array_equal(np.argwhere(choices), [[0, 1]])

    def test_do_not_count_unplayed_wrist(self):
        q = dict(
            keys=np.zeros((2, 12, 2, 8), "f"),
            seat=np.array([0, 1]),
            tick=np.array([9, 9]),
            prior=np.zeros((2, 3), "f"),
        )
        q["keys"][:, 4, :, 7] = 9
        y = np.zeros((2, d.N + 1, len(d.FIELDS)), "f")
        y[0, :, d.FIELDS.index("last")] = 40
        y[1, :, d.FIELDS.index("last")] = 17
        snaps = a.snap(q, q["prior"], np.array([0, 0]), y)
        np.testing.assert_array_equal(snaps.sum(2), [[1, 1], [0, 0]])


class Contested(unittest.TestCase):
    def test_smoothing_before_selection(self):
        rng = np.random.default_rng(7218)
        now = np.zeros((40, 3), "f")
        last = now.copy()
        last[:, 1:3] = rng.uniform(-10, 10, (len(last), 2))
        plans = d.menu(now, rng.choice([-1.0, 1.0], len(now)).astype("f"), now)
        valid = c.feasible(last, now, plans)
        for i in range(len(now)):
            for j in range(1, d.N):
                self.assertEqual(valid[i, j], strikepath.compatible(last[i], now[i], plans[i, j]))
        z = np.zeros((2, 1, d.N, 12 + len(trajectory.EVENTS)), "f")
        z[:, :, 1, 12] = 1
        z[:, :, 2, 12] = 0.6
        allowed = np.ones((1, d.N), bool)
        allowed[0, 1] = False
        chosen, _ = trajectory.rank(z, np.array([False]), 0.1, 0.6, valid=allowed)
        self.assertEqual(chosen[0], 2)
        allowed[0, 0] = False
        with self.assertRaisesRegex(ValueError, "feasible"):
            trajectory.rank(z, np.array([False]), 0.1, 0.6, valid=allowed)

    def test_dual_forecasts_and_close_race(self):
        o = np.zeros((2, 92), "f")
        o[:, 10] = [1, -1]
        o[:, 14] = 1
        state = np.zeros((2, 21), "f")
        state[:, :3] = [[0.18, 0.42, 0.4], [0.73, 0.19, 0.08]]
        old = np.zeros((2, 3), "f")
        ask = np.zeros((2, 8), "f")
        model = motion.Motion(65, 15, 16).eval()
        response = model, tuple(np.full(size, v, "f") for size in (65, 15, (3, 6)) for v in (0, 1)), {}
        width = tipcast.signals(o, o, o).shape[-1]
        other = tipcast.Forecast(width, 16).eval(), np.zeros(width, "f"), np.ones(width, "f")
        for p in other[0].parameters():
            p.data.zero_()
        x, k, axes, mask, paths = c.encode(o, o, o, state, old, old, ask, response, other)
        self.assertEqual(x.shape, (2, c.INPUTS))
        self.assertEqual(k.shape, (2, d.N, c.OPTIONS))
        self.assertEqual(axes.shape, (2, 2, 2))
        self.assertEqual(paths.shape, (2, d.N, 3, 3))
        self.assertGreater(mask[0].sum(), 1)
        self.assertEqual(mask[1].sum(), 1)
        o[:, 29] = 3
        self.assertFalse(c.permitted(o, state).any())

    def test_support_requires_moving_control_and_restraint(self):
        basic = dict(margin=0, ga=0, bad=1, speedOwn=0.5)
        row = dict(before=basic, repeat=basic, after={**basic, "margin": 1}, changed=10)
        snaps = np.zeros((10, 2, 12), bool)
        self.assertTrue(c.supports(row, snaps))
        row["after"]["speedOwn"] = 0.4
        self.assertFalse(c.supports(row, snaps))
        row["after"]["speedOwn"] = 0.6
        snaps[:2, 1, 3] = True
        self.assertFalse(c.supports(row, snaps))
        self.assertEqual(row["afterStroke"], [0, 2])
