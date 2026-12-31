import unittest
import numpy as np
from research.duel import tipcast, unhook, firstpull, tipcheck


class TestTip(unittest.TestCase):
    def fixture(self):
        o = np.zeros((2, 12, 152), "f")
        o[..., 10] = o[..., 14] = 1.0
        o[:, :, 11:13] = np.array([[1, 1], [-4, -1]])[:, None, :]
        o[:, :, 15:17] = np.array([[1, 1], [2, -1]])[:, None, :]
        o[:, :, 24:26] = o[:, :, 15:17]
        o[1, :, 24] += 0.03 * np.arange(12)
        o[0, 3:, 86] = 3 - o[1, :-3, 24]
        o[0, 3:, 87] = 1
        o[1, 3:, 86] = 2
        o[1, 3:, 87] = -1
        return o, np.ones((2, 12), bool), np.array([4, 4])

    def test_future_is_only_a_label(self):
        o, valid, games = self.fixture()
        a = tipcast.extract(o, valid, games)
        np.testing.assert_allclose(a["dest"][0, :, 0], [0.91, 0.82, 0.73], atol=1e-5)
        o[1, 9, 24] += 0.6
        b = tipcast.extract(o, valid, games)
        self.assertEqual(b["dest"][0, 2, 2], 0)
        self.assertEqual(a["dest"][0, 2, 2], 1)
        np.testing.assert_array_equal(a["x"], b["x"])
        o[0, 3, 86] += 0.2
        with self.assertRaisesRegex(ValueError, "delay"):
            tipcast.extract(o, valid, games)

    def test_lag_and_mirror(self):
        o, _, _ = self.fixture()
        a = o[0, :1]
        a[0, 84:86] = [2, 1]
        np.testing.assert_allclose(
            tipcast.reference(a)[0], [[0.2, 0.1], [0.4, 0.2], [0.6, 0.3]], atol=1e-6
        )
        a[0, 13:15] = [1, 0]
        np.testing.assert_allclose(tipcast.relative(a, o[1, :1], o[1, :1, 15:17]), [[1, -1]])
        self.assertFalse(tipcast.passed([]))

    def test_exchange_transfer(self):
        o, _, _ = self.fixture()
        shape = tipcast.signals(o[:, 3], o[:, 2], o[:, 0]).shape[1]
        bundle = (tipcast.Forecast(shape, 16).eval(), np.zeros(shape, "f"), np.ones(shape, "f"))
        count, part = tipcheck.measure(bundle, o.transpose(1, 0, 2), True)
        self.assertEqual(count, 6)
        self.assertEqual(tuple(part["dest"].shape), (6, 3, 3))
        self.assertEqual(tuple(part["pred"].shape), (6, 3, 3))
        o[0, 3, 82] = 6
        self.assertEqual(len(tipcheck.measure(bundle, o.transpose(1, 0, 2), True)[1]["dest"]), 5)
        with self.assertRaisesRegex(ValueError, "both original views"):
            tipcheck.measure(bundle, o[0])
        o[:, :, 17] = 7
        self.assertIsNone(tipcheck.measure(bundle, o.transpose(1, 0, 2)))

    def test_stream_is_local(self):
        o, _, _ = self.fixture()
        shape = tipcast.signals(o[:, 3], o[:, 2], o[:, 0]).shape[1]
        net = tipcast.Forecast(shape, 16).eval()
        bundle = (net, np.zeros(shape, "f"), np.ones(shape, "f"))
        batch = tipcast.predict(bundle, o[:, 3], o[:, 2], o[:, 0])
        for a in range(2):
            for ref, row in zip(
                batch,
                tipcast.predict(bundle, o[a : a + 1, 3], o[a : a + 1, 2], o[a : a + 1, 0]),
                strict=True,
            ):
                np.testing.assert_allclose(ref[a], row[0], atol=1e-5)


class TestPull(unittest.TestCase):
    def trace(self, change):
        t = np.arange(240)
        us = (t >= 50) & (t < change)
        rival = (t < 50) | (t > max(change, 64))
        out = unhook.metrics(
            us, rival, (t == 50) | (t == change), t == change, t < 0, t * 0 + 5, t * 0 + 1.3, 44
        )
        return dict(zip(unhook.ADDED, out, strict=True))

    def test_shared_loss_is_not_control(self):
        a = self.trace(59)
        self.assertEqual(
            (a["complete"], a["firstDuration"], a["returns"], a["sharedLoss"]), (0, 9, 1, 1)
        )
        b = self.trace(113)
        self.assertEqual((b["complete"], b["returns"], b["separated"]), (1, 1, 1))
        c = self.trace(159)
        self.assertEqual((c["complete"], c["returns"], c["safeTime"]), (1, 0, 1))

    def test_opposite_exit_directions(self):
        d = unhook.vectors(*[np.array(v, "f") for v in [[0, 2], [0.37, 2], [0, 0], [0.4, 4]]])
        self.assertEqual(d.shape, (6, 2))
        self.assertLess(d[0, 0], 0)
        self.assertLess(d[1] @ d[2], 0)

    def test_gates(self):
        z = np.zeros((12, 8, len(firstpull.FIELDS)), "f")
        for name in ("complete", "clean"):
            z[:, 1, firstpull.FIELDS.index(name)] = 1
        z[:, :, firstpull.FIELDS.index("clock")] = 160
        z[:, 1, firstpull.FIELDS.index("own")] = 0.4
        chosen = np.ones(12, int)
        edits = np.ones((12, 8))
        good = firstpull.evaluate(z, chosen, edits)
        self.assertTrue(firstpull.passed(good))
        for field in ("ga", "breakaway", "reversals"):
            d = dict(good, after=dict(good["after"]))
            d["after"][field] += 2
            self.assertFalse(firstpull.passed(d))
        self.assertTrue(firstpull.matched(z, np.zeros(12)).all())
        z[1, -1, firstpull.FIELDS.index("returns")] = 1
        self.assertEqual(firstpull.matched(z, np.zeros(12)).sum(), 11)
