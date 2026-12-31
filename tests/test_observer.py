"""Possession, opponent vision and own wrist reaction under the public sensor contract."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Need PyTorch and NumPy") from exc


def sample():
    o = np.zeros((2, 8, 152), "f")
    o[:, :, [10, 14, 16, 17, 18, 25, 26, 29, 34, 81, 82, 94]] = [
        1,
        1,
        1.8,
        1.8,
        0.1,
        2,
        0.06,
        0.2,
        -36,
        -1,
        1,
        120,
    ]
    o[0, :, 11] = np.arange(8) * 0.1
    o[1, :, 11] = -o[0, :, 11]
    o[1, :, 10] = -1
    o[:, :, 86:88] = o[:, :, 80:82] - o[np.array([1, 0]), :, 24:26]
    return o


class Vision(unittest.TestCase):
    def test_whose_blade_and_three_step_label(self):
        from research.duel import anticipate

        o = sample()
        o[1, 6, 24] = 0.39
        valid = np.ones(o.shape[:2], bool)
        q = anticipate.labels(o, valid)
        loc = q["offset"] + anticipate.estimate(o)
        self.assertAlmostEqual(float(loc[0, 3, 2]), -0.39, places=5)
        self.assertAlmostEqual(float(loc[0, 6, 0]), -0.39, places=5)
        self.assertTrue(q["later"][0, 4])
        self.assertFalse(q["later"][0, 5])
        o[0, 4, 87] += 0.1
        with self.assertRaises(ValueError):
            anticipate.labels(o, valid)
        with self.assertRaises(ValueError):
            anticipate.labels(o[:1], valid[:1])

    def test_no_peeking_or_location_id(self):
        from research.duel import observer

        o = sample()
        orig = observer.batch(o, True)
        o[:, 6:, :] = 0
        o[1] += 5.2
        o[0, :6, 11:13] += 2
        o[0, :6, :2] = 34
        np.testing.assert_allclose(observer.batch(o, True)[0, :6], orig[0, :6], atol=3e-5)

    def test_reset_and_online_match_the_batch(self):
        from research.duel import anticipate, observer

        o = sample()
        for using in (False, True):
            x = observer.batch(o, using)
            n = x.shape[-1]
            model = (anticipate.Read if using else observer.Observer)(n, width=8, hidden=8).eval()
            p = (model, np.zeros(n, "f"), np.ones(n, "f"), dict(temperature=1.2, sticks=using))
            tr = observer.Tracker(p)
            with torch.inference_mode():
                out = model(torch.from_numpy(x).clamp(-6, 6))[0]
                target = (out[:, :, :3] / 1.2).softmax(-1).numpy()
            probs = np.stack([tr.step(o[:, i]) for i in range(o.shape[1])], 1)
            np.testing.assert_allclose(target, probs, atol=1e-5)
            if using:
                np.testing.assert_allclose(
                    tr.blade, anticipate.estimate(o[:, -1]) + out[:, -1, 12:16].numpy(), atol=1e-5
                )
            tr.reset()
            self.assertIsNone(tr.blade)
            self.assertFalse(tr.prev)
            np.testing.assert_allclose(tr.step(o[:, 0]), probs[:, 0], atol=1e-5)

    def test_reach_only_when_beaten_and_never_twice(self):
        from research.duel import rescue
        from research.mentor import student

        o = sample()[:1, 0]
        y = np.zeros((1, 21), "f")
        m = rescue.Reach(lambda x: (6, 0.8))
        ask = np.zeros((1, 8), "f")
        last = ask.copy()
        for _ in range(6):
            self.assertIsNone(m.act(o, last, ask, y)[1])
        y[0, 2] = 0.9
        o[:, 81] = 1
        self.assertIsNone(m.act(o, last, ask, y)[1])
        o[:, 81] = -1
        last[0, 7] = -7
        adjusted, detail = m.act(o, last, ask, y)
        self.assertEqual(detail[1], 6)
        self.assertGreater(adjusted[0, 7], 0)
        self.assertTrue((abs(adjusted[0, 5:] - last[0, 5:]) <= student.LIMIT).all())
        for _ in range(rescue.HORIZON - 1):
            self.assertIsNone(m.act(o, last, ask, y)[1])
        self.assertIsNotNone(m.act(o, last, ask, y)[1])
        self.assertTrue((ask == 0).all())
        m.reset()
        self.assertIsNone(m.first)
        self.assertEqual(m.changes, 0)


class Motion(unittest.TestCase):
    def test_moving_origin_and_opposite_hands(self):
        from research.duel import motion

        o = sample()
        tgt = motion.targets(o)
        np.testing.assert_allclose(tgt[:, 0, :, 0], [[0.1, 0.2, 0.3]] * 2, atol=1e-6)
        np.testing.assert_allclose(tgt[:, 0, :, 1], 2, atol=1e-6)
        o[:, 1:, 13] = 1
        o[:, 1:, 14] = 0
        t = motion.targets(o)
        np.testing.assert_allclose(t[0, 0, :, 0], [-1.9, -1.8, -1.7], atol=1e-6)
        np.testing.assert_allclose(t[0, 0, :, 1], 0, atol=1e-6)

    def test_wrist_does_not_move_forecast_puck(self):
        from research.duel import motion

        o = sample()[0, 0:2].copy()
        o[1] = o[0]
        old = np.zeros((2, 3), "f")
        q = np.zeros((2, 8), "f")
        q[0, 7] = 8
        x = motion.sensors(o, old, 1)
        u = motion.command(o, old, q)
        self.assertGreater(np.linalg.norm(u[0] - u[1]), 1)
        m = motion.Motion(x.shape[-1], u.shape[-1], width=24).eval()
        with torch.inference_mode():
            pred = m(torch.from_numpy(x), torch.from_numpy(u))
        torch.testing.assert_close(pred[0, :, 3:], pred[1, :, 3:])
        self.assertGreater(float((pred[0, :, :3] - pred[1, :, :3]).abs().max()), 1e-8)

    def test_three_four_three_clock(self):
        from research.duel import motion

        o = sample()[0, :3]
        o[:, 27] = 1
        r = motion.reference(o, np.arange(3))
        np.testing.assert_allclose(
            r[:, :, 0], [[0.03, 0.07, 0.10], [0.04, 0.07, 0.10], [0.03, 0.06, 0.10]], atol=1e-6
        )


class Recovery(unittest.TestCase):
    def test_turns_stop_as_soon_as_the_other_player_takes_over(self):
        from types import SimpleNamespace
        from research.duel import settle

        o = sample()[:1, 0]
        tracker = SimpleNamespace(n=14, blade=np.ones((1, 4), "f"))
        order = np.zeros((1, 8), "f")
        y = np.zeros((1, 21), "f")
        m = settle.Settle(lambda z: (1, 0.7))
        y[0, 1] = 0.9
        self.assertIsNone(m.first)
        np.testing.assert_array_equal(order, m.act(o, order, order, y, tracker))
        y[0, 1:3] = 0, 0.95
        np.testing.assert_array_equal(order, m.act(o, order, order, y, tracker))
        y[0, 1:3] = 0.95, 0
        across = m.act(o, order, order, y, tracker)
        self.assertEqual(across[0, 2], 1)
        self.assertEqual(m.first.shape, (145,))
        self.assertTrue((m.first[[0, 1, 11, 12]] == 0).all())
        self.assertEqual(m.active, 4)
        y[0, 1:3] = 0.1, 0.88
        np.testing.assert_array_equal(order, m.act(o, order, order, y, tracker))
        self.assertEqual(m.active, 0)
        self.assertEqual(m.changes, 1)
        self.assertEqual(int(order.sum()), 0)

    def test_zero_option_and_rate_limits_for_both_hands(self):
        from research.duel import settle
        from research.mentor import student

        o = sample()[:, 0]
        prior = np.tile([3.0, -23.0, 89.0], (2, 1)).astype("f")
        order = np.zeros((2, 8), "f")
        order[:, 5:] = [4, -24.8, 78]
        new = settle.requests(o, prior, order)
        np.testing.assert_array_equal(new[:, 0], order)
        self.assertTrue((np.abs(new[:, :, 5:] - prior[:, None]) <= student.LIMIT).all())
        self.assertTrue((new[:, :, 5:] <= student.HI).all())
        self.assertTrue((new[:, :, 5:] >= student.LO).all())
        self.assertEqual(new[0, 1, 0], -new[1, 1, 0])
        self.assertTrue((new[:, :, 2] * new[:, :, 3] == 0).all())

    def test_candidate_features_include_rival_and_no_future_inputs(self):
        from research.duel import motion, settle, secure
        from types import SimpleNamespace

        o = sample()[:1, 0]
        order = np.zeros((1, 8), "f")
        y = np.zeros((1, 21), "f")
        old = order[:, 5:]
        x = motion.sensors(o, old, 1)
        a = motion.command(o, old, order)
        m = motion.Motion(x.shape[-1], a.shape[-1], width=16)
        stats = tuple(f(k, "f") for k in (x.shape[-1], a.shape[-1], (3, 6)) for f in (np.zeros, np.ones))
        points = []
        for lateral in (-0.5, 0.5):
            tracker = SimpleNamespace(n=15, blade=np.array([[lateral, 0.2, lateral, 0.3]], "f"))
            points.append(settle.context(o, old, order, y, tracker, [(0, 0, 1, 1)] * 4))
        x, q = secure.features(np.array(points), (m, stats, {}), "cpu")
        self.assertTrue(q.isfinite().all())
        self.assertFalse(torch.allclose(x[0], x[1]))
        self.assertFalse(torch.allclose(q[0], q[1]))
        points[0][11] = 32
        with self.assertRaises(ValueError):
            secure.features(np.array(points), (m, stats, {}), "cpu")

    def test_unequal_unchanged_controls_cannot_train(self):
        from research.duel import settle, secure

        a = np.zeros((2, len(settle.STEPS) + 1, len(settle.FIELDS)), "f")
        a[0, -1, settle.FIELDS.index("clean")] = 1
        self.assertEqual(secure.reliable(a).tolist(), [False, True])
        a[1, 1, [settle.FIELDS.index(k) for k in ("own", "moving", "clean", "first")]] = 1
        _, value, _ = secure.labels(a)
        self.assertGreater(value[1, 1], value[1, 0])

    def test_margin_uses_the_player_in_either_seat(self):
        from research.duel import advantage
        import copy

        v = {
            k: 0
            for k in "ga gf control shots targets escape strip pressureMoves moves pushing wall urgent danger stalls".split()
        }
        a = {
            "0000-blue": dict(
                meta=dict(
                    opening="1v1-G075-1000",
                    kind="close",
                    index=0,
                    carrier=5,
                    seconds=9,
                    seed=12,
                    players=["A", "A"],
                ),
                initial="opening",
                carrier=dict(v, control=400),
                defender=dict(v, control=300),
                ticks=900,
            )
        }
        b, c = [copy.deepcopy(a) for _ in (0, 1)]
        b["0000-blue"]["meta"]["players"] = ["A", "B"]
        b["0000-blue"]["defender"]["control"] = 350
        c["0000-blue"]["meta"]["players"] = ["B", "A"]
        c["0000-blue"]["defender"]["control"] = 280
        result = advantage.summary(a, b, c)
        self.assertAlmostEqual(result["both"]["margin"]["gain"], 0.35)
        c["0000-blue"]["meta"]["players"] = ["A", "B"]
        with self.assertRaises(ValueError):
            advantage.summary(a, b, c)
