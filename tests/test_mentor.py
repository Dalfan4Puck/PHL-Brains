"""Synthetic tests for the Link student. No CTU or downloaded weights needed."""

import unittest
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Hockey measurements need NumPy") from exc

try:
    import torch
except ImportError:
    torch = None


class Plan(unittest.TestCase):
    def test_pairs_keep_the_two_colours_together(self):
        from research.mentor.paired import paired

        a = {
            "1v1-G060-500:" + side: dict(heldFromHitShift=x, combined=x, moving=20 * x)
            for side, x in zip(("red", "blue"), (0, 1), strict=True)
        }
        b = dict(zip(a, reversed(list(a.values())), strict=True))
        result = paired(a, b)
        self.assertEqual(result["firstHoldMatrix"], [[0, 1], [1, 0]])
        self.assertEqual(result["resampledHigh"], [0, 0, 0])
        self.assertEqual(result["byGame"], {"G060": [0, 0, 0]})
        a.pop("1v1-G060-500:red")
        with self.assertRaises(ValueError):
            paired(a, a)

    def test_paired_schedule(self):
        from research.mentor.play import schedule

        used = set()
        for group, size in (("loose", 15), ("rush", 9), ("transfer", 16)):
            rows = list(schedule(group))
            self.assertEqual(len(rows), 2 * size)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertNotIn(a[0].id, used)
                used.add(a[0].id)
                self.assertEqual(a[0].id, b[0].id)
                self.assertEqual(a[1], b[1])
                self.assertEqual({a[3], b[3]}, {0, 5})
        self.assertEqual(len(used), 40)
        self.assertEqual(
            [(p.id, s) for p, s, c, _ in schedule("loose") if c == "focus"][:2],
            [("1v1-G063-13788", 950), ("1v1-G063-6445", 951)],
        )


@unittest.skipIf(torch is None, "Requires the optional PyTorch training dependencies")
class LinkStudent(unittest.TestCase):
    def sample(self):
        x = np.zeros((2, 152), "f")
        x[:, 10] = 1
        x[:, 14] = 1
        x[:, [15, 16, 24, 25]] = [0.6, 1.3, -0.2, 2.0]
        x[:, 19] = 2
        return x

    def test_pressure_follows_the_visible_opponent(self):
        from research.mentor.student import pressure

        o = self.sample()
        o[:, 82] = 1.85
        o[:, 86:88] = [0.9, 1.3]
        q = o.copy()
        q[:, 86] -= 0.2
        self.assertGreater(np.linalg.norm(pressure(o, o) - pressure(q, o)), 0.1)
        o[:, 82] = q[:, 82] = 120
        np.testing.assert_array_equal(pressure(o, o), pressure(q, o))

    def test_no_future_or_rollout_outcome_in_pressure_inputs(self):
        from research.mentor.fit import prepare

        s = dict(
            obs=np.tile(self.sample(), (45, 1)),
            ctrl=np.zeros((90, 3, 8), "f"),
            cuts=np.array([0, 90]),
            trace=np.zeros((300, 5)),
            tcuts=np.array([0, 300]),
            coord=np.array([[21, 4000, 0]]),
        )
        x, y, *_ = prepare(s, True)
        s["trace"][45:, :] = 1.0
        s["obs"][14:, 86:88] = 0.6
        s["obs"][14:, 26] = 0.5
        u, v, *_ = prepare(s, True)
        np.testing.assert_array_equal(x[:, :14], u[:, :14])
        self.assertFalse(np.array_equal(y[:, :14], v[:, :14]))

    def test_renewal_labels_are_episode_local(self):
        from research.mentor.fit import prepare

        s = dict(
            obs=np.tile(self.sample(), (90, 1)),
            ctrl=np.zeros((180, 3, 8), "f"),
            cuts=np.array([0, 90, 180]),
            trace=np.zeros((600, 5)),
            tcuts=np.array([0, 300, 600]),
            coord=np.array([[21, 4000, 0], [21, 4000, 5]]),
        )
        x, y, *_ = prepare(s, True, True)
        s["trace"][:300, :] = 1.0
        u, v, *_ = prepare(s, True, True)
        np.testing.assert_array_equal(x, u)
        np.testing.assert_array_equal(y[1], v[1])
        self.assertEqual(v[0, 5, 38], 1.0)
        self.assertEqual(v[1, 0, 32], 0.0)

    def test_intervention_can_return_to_recorded_angles(self):
        from research.mentor.retake import bounded
        from research.mentor.student import LIMIT

        a = np.array([0.0, 30.0, 0.0])
        b = np.array([-1.0, 31.0, -32.0])
        q = np.array([4.0, 80.0, 87.0])
        for n in [2, 1]:
            step = bounded(q, a, b, n)
            self.assertTrue(np.all(abs(a - step) <= LIMIT))
            self.assertTrue(np.all(abs(b - step) <= n * LIMIT))
            a = step

    def test_mirror_and_react(self):
        from research.mentor.student import features, reset_wrist
        from research.brain.net import mirror

        x = self.sample()

        def feat(o):
            return features(o, o, reset_wrist(o), np.zeros((2, 3), "f"), np.zeros((2, 5), "f"))

        m, _ = mirror(torch.from_numpy(x), torch.zeros((2, 8)))
        np.testing.assert_allclose(feat(m.numpy()), feat(x))
        q = x.copy()
        q[:, 19] *= -1
        self.assertGreater(np.linalg.norm(feat(q) - feat(x)), 0.1)

    def test_outcome_labels_cannot_enter_motor_inputs(self):
        from research.mentor.fit import prepare

        items = dict(
            obs=np.tile(self.sample(), (30, 1)),
            ctrl=np.zeros((60, 3, 8), "f"),
            cuts=np.array([0, 60]),
            trace=np.zeros((200, 5)),
            tcuts=np.array([0, 200]),
            coord=np.array([[1, 1, 1]]),
        )
        x, y, *_ = prepare(items)
        items["trace"][:] = 1
        u, v, *_ = prepare(items)
        np.testing.assert_array_equal(x, u)
        self.assertFalse(np.array_equal(y, v))
        items["obs"][8:, 15] = 33.0
        items["ctrl"][8:, :, 7] = 90.0
        z, *_ = prepare(items)
        np.testing.assert_array_equal(x[:, :8], z[:, :8])

    def test_retouch_sees_only_played_history(self):
        from research.mentor.retouch import labels
        from research.mentor.student import Wrist, Motor

        rng = np.random.default_rng(42)
        obs = np.tile(self.sample(), (60, 1))
        obs[:, [15, 16, 19, 20, 24, 25, 26, 29]] = rng.normal(size=(len(obs), 8))
        items = dict(
            obs=obs,
            ctrl=np.zeros((120, 3, 8), "f"),
            cuts=np.array([0, 60, 120]),
            tcuts=np.array([0, 200, 400]),
            trace=np.zeros((400, 5), bool),
            coord=np.array([[1, 1, 1], [2, 1, 1]]),
        )
        x, y, *_ = labels(items)
        items["trace"][:200, :3] = True
        z, t, *_ = labels(items)
        np.testing.assert_array_equal(x, z)
        np.testing.assert_array_equal(y[1], t[1])
        self.assertTrue(t[0, 5, 39])
        self.assertFalse(t[0, 5, 37])
        items["trace"][25:28, 1] = False
        items["trace"][28, 3] = True
        _, q, *_ = labels(items)
        self.assertTrue(q[0, 5, 37])
        # Same featurization online and in the trainer, including the past three.
        n = x.shape[-1]
        net = Wrist(n, width=12, memory=8, outputs=53)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
        motor = Motor((net, np.zeros(n, "f"), np.ones(n, "f"), dict(approach=1, opposed=True)))
        readback = []
        net.eye[0].register_forward_pre_hook(lambda m, a: readback.append(a[0].numpy().copy()))
        from research.mentor.student import reset_wrist

        for j in [0, 60]:
            motor.reset()
            for i in range(j, j + 5):
                if i > j:
                    motor.old = np.zeros((1, 3), "f")
                    motor.rate = -reset_wrist(obs[j : j + 1]) if i == j + 1 else np.zeros((1, 3), "f")
                motor.step(obs[i : i + 1], np.zeros((1, 5), "f"))
        np.testing.assert_allclose(
            np.concatenate(readback).reshape(2, 5, n), x[:, :5].clip(-6, 6), atol=1e-5
        )

    def test_direct_edit_protects_reference_and_limits_spillover(self):
        from research.mentor.weightedit import direction, local_key

        rng = np.random.default_rng(72)
        h = rng.normal(size=20)
        guard = rng.normal(size=(3, 20))
        cov = np.diag(np.arange(1, 21) ** 2)
        plain = direction(h, guard)
        reduced = local_key(h, guard, cov)
        for key in (plain, reduced):
            self.assertAlmostEqual(key @ h, 1.0)
            np.testing.assert_allclose(guard @ key, 0, atol=1e-7)
        self.assertLess(reduced @ cov @ reduced, plain @ cov @ plain)
        with self.assertRaises(ValueError):
            direction(h, np.vstack([guard, h]))

    def test_router_history_is_private_to_each_shift(self):
        from research.mentor.route import Routed, lessons
        from research.mentor.student import Wrist, Motor, save

        items = dict(
            obs=np.tile(self.sample(), (60, 1)),
            ctrl=np.zeros((120, 3, 8), "f"),
            cuts=np.array([0, 60, 120]),
            trace=np.zeros((400, 5)),
            tcuts=np.array([0, 200, 400]),
            coord=np.array([[1, 1, 1], [2, 1, 1]]),
        )
        x, y, *_ = lessons(items)
        items["trace"][:200] = 1
        z, t, *_ = lessons(items)
        np.testing.assert_array_equal(x, z)
        np.testing.assert_array_equal(y[1], t[1])
        self.assertTrue(t[0, 59, 0])
        self.assertFalse(t[0, 0, 0])
        self.assertFalse(t[1, 0, 0])
        n = x.shape[-1]

        def net(outputs):
            return Wrist(n, width=20, memory=8, outputs=outputs).config

        model = Routed(net(37), net(45), net(8))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "selector.npz"
            save(
                p,
                model,
                np.zeros(n, "f"),
                np.ones(n, "f"),
                dict(kind="lesson2", opposed=True, router=True),
            )
            m = Motor(p)
            a = self.sample()

            def act():
                return m.step(a, np.zeros((2, 5), "f"), np.zeros((2, 3), "f"))

            first = act()
            act()
            m.reset()
            np.testing.assert_array_equal(act(), first)
            self.assertTrue(np.isfinite(first).all())

    def test_roundtrip_reset(self):
        from research.mentor.student import Wrist, Motor, save

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "student.npz"
            net = Wrist(91, width=32, memory=8)
            save(path, net, np.zeros(91, "f"), np.ones(91, "f"), {})
            m = Motor(path)
            a = self.sample()

            def u():
                return m.step(a, np.zeros((2, 5), "f"))

            first = u()
            u()
            m.reset()
            np.testing.assert_array_equal(u(), first)
            self.assertTrue(np.isfinite(first).all())

    def test_second_lesson_steers_both_directions(self):
        from research.mentor.student import Wrist, Motor

        m = Wrist(91, width=32, memory=8, outputs=31)
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
            m.motor[-1].bias[27] = 9.0
            m.motor[-1].bias[30] = 5.0
        motor = Motor((m.eval(), np.zeros(91, "f"), np.ones(91, "f"), {"kind": "lesson2"}))
        a = self.sample()
        a[:, 10] = [1, -1]
        before = motor.step(a, np.zeros((2, 5), "f"), np.zeros((2, 3), "f"))
        after = motor.step(a, np.zeros((2, 5), "f"), np.zeros((2, 3), "f"))
        self.assertAlmostEqual(float(np.abs(after[:, 0] - before[:, 0]).sum()), 2.0)
        self.assertAlmostEqual(float(np.sum(after[:, 0] - before[:, 0])), 0.0)


class Handling(unittest.TestCase):
    def test_sustained_impulse_and_retouch_are_distinct(self):
        from research.mentor.outcomes import friction

        held = np.ones(50, bool)
        tap = held.copy()
        face = ~held
        row = friction(held, tap, face, held)
        self.assertEqual(row["moving"], 50)
        self.assertEqual(row["movingOutside50"], 0)
        self.assertEqual(row["pinnedHold"], 1)
        self.assertEqual(row["noFaceHeld"], 1)
        self.assertEqual(row["retouch"], 0)
        tap[15:18] = False
        face[18] = True
        row = friction(held, tap, face, held)
        self.assertEqual(row["pinnedHold"], 0)
        self.assertEqual(row["retouchClear"], 1)
        self.assertEqual(row["movingOutside50"], 50)
        self.assertEqual(row["movingOutside25"], 18)

    def test_witness(self):
        from research.mentor.handling import crossings

        n = 70
        held = np.ones(n, bool)
        fore = np.isin(np.arange(n), [8, 12])
        back = np.isin(np.arange(n), [35, 39])
        z = np.zeros((n, 2))
        puck = z.copy()
        puck[20:, 0] = 0.9
        right = z.copy()
        right[:, 0] = 1.0

        def result():
            return list(crossings(held, fore, back, z, puck, puck, right))[0]

        self.assertEqual(result()["original"], (8, 35))
        self.assertEqual(result()["combined"], (12, 35))
        # Removing a supporting touch keeps the original but loses the repeat criterion.
        back[39] = False
        self.assertNotIn("combined", result())
        back[39] = True
        puck[:, 0] = 1.0
        right[:20] = [0, 1]
        self.assertIn("original", result())
        self.assertNotIn("fixedAxis", result())
        self.assertNotIn("onIce", result())
        self.assertNotIn("combined", result())


class Deflection(unittest.TestCase):
    def test_crossed_inputs_and_equal_pose(self):
        from research.mentor.deflect import verify

        def branch(sign, cmd):
            d = dict(
                b=np.zeros((61, 10, 48)),
                f=np.zeros((61, 12)),
                spin=np.zeros((61, 7)),
                extra=np.zeros((61, 10, 12)),
                commands=np.zeros((60, 10, 12)),
                ticks=np.zeros((200, 623)),
            )
            d["f"][0, 7] = 2.0 * sign
            d["commands"][:, 0, 7] = cmd
            return d

        q = [branch(-1, -3), branch(1, 5), branch(-1, 5), branch(1, -3)]
        self.assertEqual(verify(q)["yaw"], 8)
        q[2]["commands"][0, 0, 7] = 5.01
        with self.assertRaises(ValueError):
            verify(q)
        q[2]["commands"][0, 0, 7] = 5
        q[3]["b"][0, 0, 1] = 1
        with self.assertRaises(ValueError):
            verify(q)
