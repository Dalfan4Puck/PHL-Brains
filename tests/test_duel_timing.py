"""Re-evaluate a shot after the wait, including when the rival has taken it away."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and torch") from exc

from research.duel import breakin, timed, timing, shooter, decisiontime as dt
from tests.test_duel_threat import attempt


class BrokenPose(unittest.TestCase):
    def test_teleport_rejects_whole_branch(self):
        frame = SimpleNamespace(b=np.zeros((10, 48), "f"))
        frame.b[0, 6] = 44
        timed.check_pose(frame)
        for v in (130.0, float("nan")):
            frame.b[5, 4] = v
            with self.assertRaises(FloatingPointError):
                timed.check_pose(frame)


class Pressure(unittest.TestCase):
    def setUp(self):
        self.o = np.zeros((1, 152), "f")
        self.o[0, 40] = 1
        self.o[0, 14] = 1
        self.u = np.zeros((1, 8), "f")
        self.features = []

        def choose(x):
            self.features.append(x)
            return 1, 0.1

        self.bot = timing.Timing(SimpleNamespace(base=SimpleNamespace(nets=None)), choose, once=True)

        def offer(bot, x, old):
            bot.offers.append(dict(finish=0.25, target=0.51))
            return 1, np.tile([1, 5, x["puck.right"]], (13, 1))

        p = patch.object(shooter.Release, "offer", offer)
        p.start()
        self.addCleanup(p.stop)

    def step(self):
        return self.bot.act(self.o, self.o, self.u, self.u)

    def test_later_shot_uses_live_plan_and_live_wrist(self):
        self.o[0, 15] = 9
        for _ in range(4):
            self.assertIs(self.step(), self.u)
        self.o[0, 15] = -9
        self.assertEqual(self.step()[0, 7], -9)
        self.assertEqual((self.bot.changes, len(self.features)), (1, 1))
        self.assertEqual(self.bot.first[0], 0)
        self.assertTrue(np.isfinite(self.bot.first[1]).all())
        self.bot.reset()
        self.assertIsNone(self.bot.first)
        self.assertEqual(self.bot.wait, 0)

    def test_no_order_to_shoot_after_a_loss(self):
        self.step()
        self.assertGreater(self.bot.wait, 0)
        self.o[0, 40] = 0
        with patch.object(shooter.Release, "offer", return_value=(-1, None)):
            for _ in range(10):
                self.assertIs(self.step(), self.u)
        self.assertEqual(self.bot.wait, 0)
        self.assertEqual(self.bot.changes, 1)

    def test_distance_precision_and_speed_require_a_target(self):
        shots = [attempt(12, 0, False), attempt(13, 0, True), attempt(21, 5, True)]
        r = dict(zip(timed.SHOT_FIELDS, timed.count(shots, 0), strict=True))
        self.assertEqual(
            [r[k] for k in ("attempts", "targets", "saved", "long", "hard")], [2, 1, 1, 1, 1]
        )
        self.assertEqual(len(set(timed.FIELDS)), len(timed.FIELDS))
        for flag in False, True:
            a = timing.actions(flag)
            self.assertEqual(len(np.unique(a, axis=0)), len(a))


class Crease(unittest.TestCase):
    def setUp(self):
        self.q = dict(
            game=np.array([3, 30, 30, 30, 30, 30]),
            focus=np.array([0, 5, 0, 5, 0, 0]),
            tick=np.arange(6) + 100,
            roles=np.ones((6, 10)),
            hand=np.ones((6, 10)),
            people=np.zeros((6, 5, 10, 20)),
            puck=np.zeros((6, 5, 6)),
        )
        self.q["people"][:, :, 4, 1] = -39000
        self.q["people"][:, :, 9, 1] = 39000
        self.q["people"][1, :, 4, 1] = -44915
        self.q["people"][2, :, 9, 0] = 3110
        self.q["people"][3, :, 4, 1] = -35500
        self.q["people"][4, :, 9, 1] = 40400

    def test_both_nets_all_criteria(self):
        np.testing.assert_array_equal(breakin.available(self.q), [1, 0, 0, 0, 0, 1])
        self.q["roles"][1, 4] = 0
        with self.assertRaises(ValueError):
            breakin.available(self.q)

    def test_restore_only_the_opposing_keeper(self):
        with (
            patch.object(breakin.openings, "legal", return_value=True),
            patch.object(breakin.openings, "built"),
        ):
            group, j = breakin.reseat(self.q, 1)
            self.assertEqual(self.q["game"][j], 30)
            np.testing.assert_array_equal(group["people"][1, :, 4], self.q["people"][j, :, 4])
            self.assertFalse(breakin.available(self.q)[1])
            self.assertTrue(breakin.available(group)[1])
            self.assertEqual(np.count_nonzero(group["people"] != self.q["people"]), 5)
            with self.assertRaises(ValueError):
                breakin.reseat(group, 1)
            self.q["game"][1] = 7
            with self.assertRaises(ValueError):
                breakin.reseat(self.q, 1)

    def test_input_identity_seats_and_unfiltered_accounting(self):
        tag = dict(models=["a", "b", "start", "d", "e"], seed=5)
        route = np.array([[30, 101, 5, 0, 1], [3, 100, 0, 0, 0]])
        with (
            patch.object(dt, "TOTAL", 6),
            patch.object(dt.run, "digest", return_value="start"),
            patch.object(dt.pool, "load", return_value=self.q),
        ):
            np.testing.assert_array_equal(dt.opening_mask(None, route, tag), [False, True])
            self.assertEqual((tag["excludedSource"], tag["excludedUsed"]), (4, 1))
            for col in range(5):
                z = route.copy()
                z[0, col] += 1
                with self.assertRaises(ValueError):
                    dt.opening_mask(None, z, tag)
            tag["models"][2] = "changed"
            with self.assertRaises(ValueError):
                dt.opening_mask(None, route, tag)


class CompareShots(unittest.TestCase):
    def test_duplicate_is_a_check_and_never_a_choice(self):
        y = np.zeros((4, 5, len(dt.NAMES)), "f")
        k = dt.NAMES.index
        y[:, :, k("clock")] = 150
        y[0, -1, k("goal")] = 1
        y[1, -1, k("otherTargets")] = 1
        y[2, -1, k("own")] = 0.09
        y[3, 2, k("targets")] = 1
        np.testing.assert_array_equal(dt.stable(y, np.zeros(4)), [0, 0, 0, 1])
        out = dt.targets(y)
        self.assertEqual(out.shape[:2], (4, 4))
        np.testing.assert_array_equal(out[:, 0], 0)
        self.assertGreater(out[3, 2, 0], 0)
        with self.assertRaises(ValueError):
            dt.results(y, np.array([0, 0, 0, 4]))
        result = dt.results(y, np.array([0, 0, 0, 2]))
        self.assertEqual((result["changed"], result["after"]["targets"]), (1, 1.0))
        self.assertFalse(dt.passes(result, False))

    def test_cannot_buy_shots_by_giving_up_goals_or_skating(self):
        y = np.zeros((60, 4, len(dt.NAMES)), "f")
        k = dt.NAMES.index
        y[:, :, k("clock")] = 150
        y[:, :, k("moving")] = 0.4
        y[:, 1, k("targets")] = 1
        y[:, 1, k("own")] = 0.2
        chosen = np.ones(60, int)
        self.assertTrue(dt.passes(dt.results(y, chosen), False))
        self.assertTrue(dt.passes(dt.results(y, chosen), True))
        y[4, -1, k("clean")] = 1
        self.assertFalse(dt.passes(dt.results(y, chosen), True))
        y[4, 1, k("goal")] = -1
        self.assertFalse(dt.passes(dt.results(y, chosen), False))
        y[4, 1, k("goal")] = 0
        y[:, 1, k("moving")] = 0.3
        self.assertFalse(dt.passes(dt.results(y, chosen), False))
