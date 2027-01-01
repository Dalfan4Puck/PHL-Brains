import unittest
import numpy as np
from research.duel import loosecheck as l


class Loose(unittest.TestCase):
    def test_each_sample_one_category(self):
        b = np.zeros((7, 10, 48), "f")
        p = np.zeros((7, 6), "f")
        b[:, :, 4] = 6
        b[:, :, 22] = 6
        b[:, :, 28] = 1
        b[:6, 0, 4] = 1
        b[:4, 0, 22] = 0.1
        b[:4, 0, 24] = -1.33
        p[0, 1] = 0.39
        b[:2, 4, 4] = 0.4
        b[2, 0, 11] = 9
        b[5, 5, 4] = 0.6
        area, solo, _, _ = l.zones(p, b)
        np.testing.assert_array_equal(area, np.arange(len(l.ZONES)))
        np.testing.assert_array_equal(solo, [-1, -1, 0, 0, 0, -1, -1])
        b[2, 5, 22] = 0.2
        b[2, 5, 24] = -1.33
        self.assertEqual(l.zones(p, b)[0][2], 3)

    def test_count_first_opportunity_and_end(self):
        owner = np.r_[np.full(5, -1), 5, np.full(23, -1), 0, np.full(50, -1), 5, np.full(38, -1)]
        solo = np.full(len(owner), -1)
        solo[6:29] = 0
        solo[30:53] = 0
        solo[53:80] = 1
        solo[81:101] = 1
        stage, spells = l.spells(owner, solo, {30}, {3})
        self.assertEqual([e["phase"] for e in spells], ["opening", "short", "long", "long"])
        self.assertEqual([e.get("won") for e in spells], [None, "self", "rival", "end"])
        self.assertTrue(spells[2]["fromCheck"])
        self.assertFalse(spells[0]["afterShot"])
        self.assertTrue(spells[1]["afterShot"])
        self.assertFalse(spells[3]["afterShot"])
        self.assertEqual(len(stage[stage >= 0]), len(owner) - 3)

    def test_attribution_and_one_tick_sensitivity(self):
        p = np.zeros((70, 6), "f")
        b = np.zeros((70, 10, 48), "f")
        b[:, :, 10] = 1
        b[:, 5, 13] = 3
        gap = np.tile([3.0, 0.3], (70, 1))
        h = np.zeros((70, 10, 8), "f")
        h[11, 5, :2] = [1, 0.4]
        p[11, 5] = 6
        owner = np.r_[np.zeros(11), np.full(31, 5), np.full(27, -1), 0]
        zone = np.full(70, 6)

        def run():
            return l.detail(42, 69, 42, zone, owner, p, h, gap, {12}, {7}, b)

        record = run()
        self.assertEqual(record["category"], "none")
        z = record["expiry"]
        self.assertEqual(
            (z["category"], z["ticks"], z["receiverGap"], z["next"]), ("same", 27, 3.0, "rival")
        )
        self.assertEqual((z["forward"], z["slip"], z["span"], z["taken"]), (3.0, 3.0, 31, True))
        self.assertTrue(z["check"])
        self.assertFalse(z["shot"])
        h[12, 5, :2] = [1, 0.004]
        self.assertLessEqual(run()["touchLag"], 30)
        h[42, 0, :2] = [1, 0.004]
        self.assertEqual(run()["category"], "rival")
        h[42, 5, :2] = [1, 0.004]
        self.assertEqual(run()["category"], "clash")
        h[42, 9, :2] = [1, 0.1]
        self.assertEqual(run()["category"], "keeper")
        h[42, 9, 7] = 1
        self.assertEqual(run()["category"], "obstruction")

    def test_no_phantom_possession(self):
        mask = np.full(20, -1)
        _, spells = l.spells(mask, mask, set(), set())
        self.assertNotIn("won", spells[0])
        self.assertTrue(spells[0]["cut"])
        self.assertEqual(l.spells(mask + 1, mask, set(), set())[1], [])
