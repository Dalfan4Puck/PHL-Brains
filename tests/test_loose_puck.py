"""Boundary cases for loose-puck conversion, using continuous 30 Hz samples."""
import unittest
from pathlib import Path
import json

try:
    import numpy as np
    from research.loose_puck.arrivals import Play, approaches, ownership
    from phl_brains.ctu import tracking
except ImportError:
    np = None


class PublishedCounts(unittest.TestCase):
    def test_totals(self):
        path = Path(__file__).resolve().parents[1] / "research" / "loose_puck" / "counts.json"
        d = json.loads(path.read_bytes())
        for k, v in d.items():
            r = v["open"]
            self.assertEqual(r["entries"], r["won"] + r["missNear"] + r["missWide"])
            self.assertEqual(r["won"], r["kept"] + r["short"] + r["unknown"])
            self.assertEqual(r["won"], sum(p["won"] for p in v["groups"].values()))
            self.assertEqual(r["entries"], sum(p["entries"] for p in v["groups"].values()))
            if k != "people":
                self.assertEqual(r["entries"], r["checked"])
                self.assertEqual(r["hits"], r["fore"] + r["back"] + r["unclear"])
                self.assertLessEqual(r["hitAndControl"], min(r["hits"], r["won"]))
        self.assertEqual([d["brain"]["open"][k] for k in ("entries", "won", "hits", "hitAndControl")],
                         [81, 40, 25, 21])
        self.assertEqual(d["people"]["easy"]["won"], 319)


@unittest.skipIf(np is None, "needs NumPy")
class ArrivalTests(unittest.TestCase):
    def play(self, n=28):
        b = np.zeros((n, 10, 13))
        b[:, [0, 5], 0] = [-4., 6.]
        b[10:, 0, 0] = -3.
        b[:, [0, 5], 7] = [-2., 4.]
        b[:, 0, 4] = 1.
        b[:, 5, 4] = -1.
        return Play("test", "one", np.zeros((n, 6)), b, np.zeros((n, 10, 7)), np.ones(10),
                    np.array([1, 0, 0, 0, 0] * 2))

    def test_three_clear_samples(self):
        a = self.play()
        a.body[-2:, 0, 7] = 0.2
        self.assertIsNone(next(approaches(a))["control"])
        a.body[-3:, 0, 7] = 0.2
        r, = approaches(a)
        self.assertEqual((r["frame"], r["near"], r["control"], r["held"]), (10, 15, 15, 3))
        self.assertTrue(r["open"] and r["nearest"])
        self.assertEqual(list(approaches(self.play(27))), [])

    def test_late_not_credited(self):
        p = self.play(29)
        p.body[-3:, 0, 7] = 0.2
        self.assertIsNone(next(approaches(p))["control"])

    def test_opponent_and_inactive_rows(self):
        p = self.play()
        p.body[10:, 5, 0] = 4.99
        p.body[13:, 5, 7] = 0.3
        r, = approaches(p)
        self.assertFalse(r["open"])
        self.assertIsNone(r["control"])
        self.assertIsNone(r["near"])
        p.body[6:9, 5, 7] = 0.3
        self.assertEqual(list(approaches(p)), [])

    def test_agrees_with_tracker(self):
        p = self.play(39)
        p.body[11:18, 0, 7] = 0.6
        p.body[21:28, 0, 7] = 0.6
        p.body[18:21, 0, 7] = 1.0
        p.body[29:, 5, 7] = 0.4
        p.flags[33:, 5, 3] = 1
        raw = np.zeros((39, 10, 20))
        raw[..., :13], raw[..., 19] = p.body, p.flags[..., 3]
        score = tracking.track(p.puck, raw, p.roles)
        owner, _, _ = ownership(p.puck, p.body, p.flags, p.roles)
        self.assertEqual([(owner == j).sum() for j in range(10)],
                         [k["possession"] for k in score["skaters"]])
        self.assertEqual(next(approaches(p))["held"], 17)

    def test_contact_clock_uses_new_impulses(self):
        from research.loose_puck.contacts import hits

        t = np.zeros((10, 623), np.float32)
        t[:3, 19 + 50:19 + 52] = [1, .03]  # one hit held in the counters for three ticks
        t[5:7, 19 + 50:19 + 52] = [1, .05]
        b = np.zeros((4, 10, 48), np.float32)
        f = np.zeros((4, 12), np.float32)
        tape = dict(ticks=t, b=b, f=f)
        ends, hit, _, _ = hits(tape)
        self.assertEqual(ends.tolist(), [2, 6, 9])
        self.assertEqual(np.flatnonzero(hit[:, 0]).tolist(), [0, 5])
        f[-1, 4] = 1
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            hits(tape)

    def test_only_his_own_hits_inside_the_window(self):
        """The window begins with the last tick of sample 10 and has 51 ticks. A mate's blade does not count for him."""
        from research.loose_puck.contacts import add, describe

        def tape(*blows):
            ticks = np.zeros((100, 623), np.float32)                    # 30 decisions of 3, 4 and 3 ticks
            ends = np.cumsum([(3, 4, 3)[i % 3] for i in range(30)]) - 1
            for slot, k in blows:                                       # the game's counters run on until the decision ends
                ticks[k:ends[ends >= k][0] + 1, 19 + 60 * slot + 50:19 + 60 * slot + 52] += [1, .03]
            return dict(ticks=ticks, b=np.zeros((31, 10, 48), np.float32), f=np.zeros((31, 12), np.float32)), int(ends[10])

        _, zero = tape()
        for blows, hit, lead in ([(0, zero + 50)], 50, False), ([(0, zero + 51)], None, False), ([(0, zero - 1)], None, True), \
                                ([(1, zero + 20)], None, False), ([(1, zero + 20), (0, zero)], 0, False):
            row = dict(frame=10, slot=0, control=3)
            add([row], tape(*blows)[0])
            self.assertEqual((row["hit"], row["lead"]), (hit, lead), blows)
        rows = [dict(frame=10, slot=0, control=None), dict(frame=10, slot=1, control=3), dict(frame=10, slot=2, control=3)]
        add(rows, tape((0, zero + 9), (2, zero + 30))[0])
        c = describe(rows)
        self.assertEqual([c[k] for k in ("checked", "hits", "hitAndControl")], [3, 2, 1])

    def test_goalie_loose_time_side_and_retention(self):
        from research.loose_puck.measure import counters, source

        a = self.play()
        a.roles[9] = 3
        a.body[:, 9, 0], a.body[:, 9, 7] = 4.99, 4.
        self.assertFalse(next(approaches(a))["open"])                   # the goalie is an opponent too
        a = self.play()
        a.body[2:5, 5, 7] = .3                                          # the other one had the puck until sample 4
        self.assertEqual(list(approaches(a)), [])
        a.side, a.group = 1, "D01"
        self.assertEqual([source(a, side) for side in (0, 1)], ["house", "brain"])
        row, = approaches(self.play())
        kept = counters(dict(row, control=0, held=n, censored=False) for n in (15, 16))
        self.assertEqual([kept[k] for k in ("won", "short", "kept")], [2, 1, 1])

    def test_late_pickup_is_censored_for_retention(self):
        from research.loose_puck.measure import scan, summary

        p = self.play()
        p.body[-3:, 0, 7] = .2
        counts = summary(*scan([p]))["people"]["open"]
        self.assertEqual([counts[k] for k in ("entries", "won", "short", "kept", "unknown")], [1, 1, 0, 0, 1])
        self.assertNotIn("hits", counts)
