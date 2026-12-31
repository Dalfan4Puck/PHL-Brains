import unittest

import numpy as np

from research.duel import distance as d


class PuckDistance(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((52, 6), "f")
        self.p[:, 1] = 0.1
        self.b = np.zeros((52, 10, 20), "f")
        self.b[:, :, 5] = 1
        self.b[:, :, 0] = 10
        self.b[:, :, 7] = 10
        self.b[:, [0, 5], 0] = 0
        self.b[:, 0, 1] = 1
        self.b[:, 5, 1] = -2
        self.b[:10, 0, 7] = 0
        self.b[14:29, 5, 7] = 0
        self.b[30:, 0, 7] = 0
        self.roles = [1, 0, 0, 0, 3] * 2

    def test_requires_a_recent_contested_transfer(self):
        r, s = d.changes(self.p, self.b, self.roles)
        self.assertEqual((r["actor"], r["length"], r["next"]), (5, 15, "opponent"))
        self.assertEqual((s["actor"], s["length"], s["next"]), (0, 22, "short"))
        self.assertEqual(r["distance"], 2.0)
        self.assertEqual(r["ahead"], 2.0)
        self.assertEqual(r["bladeRange"], 0.0)
        self.assertEqual(s["ahead"], -1.0)
        self.b[:, 2, 0] = 2
        self.roles[2] = 2
        self.assertEqual(list(d.changes(self.p, self.b, self.roles)), [])

    def test_do_not_discard_short_changes_or_mix_unavailable_buckets(self):
        self.b[27:29, 5, 7] = 10
        r, s = d.changes(self.p, self.b, self.roles)
        self.assertNotIn("bucket", r)
        z = d.compare([r, s], [s, dict(s, bucket="missing"), r])
        self.assertEqual(z["matched"], 1)
        self.assertEqual(z["summary"]["wins"], 3)
        self.assertEqual(z["summary"]["half"], 2)
        self.assertEqual(z["distance"], [1.0, 1.0])
        self.assertEqual(d.compare([], [s])["matched"], 0)

    def test_support_requires_independent_games(self):
        r, s = d.changes(self.p, self.b, self.roles)
        demo = [dict(r, game=3)] * 5
        self.assertEqual(d.supported(demo, [r] * 5)["matched"], 0)
        people = [dict(r, game=i, ahead=i) for i in range(5)]
        out = d.supported(people, [r] * 6)
        self.assertEqual(out["deleteOne"]["ahead"], [1.5, 2.5])
        self.assertEqual(out["matched"], 6)
        self.assertEqual(d.supported(people, [r] * 4)["matched"], 0)
        self.assertEqual(s["inStride"], 0.0)

    def test_gap_components_are_additive_and_signed(self):
        b = self.b[:, 5]
        r = self.b[:, 0]
        p = self.p.copy()
        b[:, :2] = 0
        r[:, :2] = 0
        r[:, 7:10] = [0, 0.1, -1]
        p[:, 2] = 1
        b[1:, 1] = 2
        p[1:, 2] = 3
        r[1:, 9] = -2
        r[1:, 1] = -1
        x = d.gap_parts(p, b, r)
        self.assertAlmostEqual(x["translation"], 3 * 51 / 52)
        self.assertAlmostEqual(x["initialGap"], 2.0)
        self.assertAlmostEqual(x["handling"], 0.0)
        self.assertAlmostEqual(x["opponentReach"], 0.0)
        # Same gain of ice, now due to the rival blade withdrawing.
        r[1:, 1] = 0
        x = d.gap_parts(p, b, r)
        self.assertAlmostEqual(x["opponentReach"], 51 / 52)
        b[1:, 4:6] = [1, 0]
        p[1:, 0] = 1
        p[1:, 2] = 2
        x = d.gap_parts(p, b, r)
        self.assertAlmostEqual(x["handling"], 0.0)
        self.assertLess(x["turn"], 0.0)
        self.assertAlmostEqual(x["gainGap"], x["translation"] + x["turn"] + x["opponentReach"])
        self.assertEqual(d.gap_parts(p * 0, b * 0, r * 0)["gainGap"], 0.0)

    def test_same_team_does_not_count(self):
        self.b[:, 1] = self.b[:, 5]
        self.roles[5] = 0
        self.roles[1] = 1
        self.assertFalse(list(d.changes(self.p, self.b, self.roles)))
