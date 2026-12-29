import unittest
from collections import Counter
from pathlib import Path

from phl_brains.ctu import compare
from progress import pairs

DATA = Path(__file__).resolve().parents[1] / "progress" / "runs"


class TestSensitivity(unittest.TestCase):
    def test_tally_matches_scorecard_for_each_actor_order(self):
        for key in ("s5-dev", "ladder-1v0", "ladder-2v1-g", "ladder-3v2-g"):
            with self.subTest(key=key):
                doc = compare.read(DATA / (key + ".json"))
                point, omit = pairs.estimate(doc)
                s = doc["summary"]
                for k in ["control", "free", "keptPerMinute", "consistency", "passesPerMinute"]:
                    self.assertEqual(point[k], s["common"][0]["rates"][k])
                all_pairs = s["pairs"]
                by_start = [p["goals"][0] - (0 if s["solo"] else p["goals"][1]) for p in all_pairs]
                self.assertEqual(point["margin"], sum(by_start) / len(by_start))
                self.assertAlmostEqual(
                    point["forwardTime"], s["forwards"][0]["controlTicks"] / 100 / len(all_pairs)
                )
                self.assertEqual(point["forwardHands"], s["forwards"][0]["handling"])
                team = s["teams"][0]
                self.assertAlmostEqual(point["targetRate"], team["targets"] * 6000 / team["timeTicks"])
                if len(all_pairs) == 1:
                    self.assertEqual(omit, [])
                else:
                    for j, v in enumerate(omit):
                        self.assertEqual(v["margin"], (sum(by_start) - by_start[j]) / (len(by_start) - 1))

    def test_solo_excludes_the_other_attempt(self):
        doc = compare.read(DATA / "ladder-1v0.json")
        self.assertTrue(doc["spec"]["solo"])
        counts = Counter()
        for x in pairs.split(doc):
            counts.update(x)
        self.assertEqual(counts["frames"], sum(leg["frames"] for leg in doc["legs"][::2]))
        self.assertEqual(counts["ticks"], doc["summary"]["teams"][0]["timeTicks"])
        self.assertNotIn("passesPerMinute", [m.key for m in pairs.measures(True)])
        self.assertIsNone(pairs.difference(None, 0.2))

    def test_same_entry_is_zero_or_unknown_and_mismatches_stop(self):
        dev = DATA / "s5-dev.json"
        orig = compare.read(dev)
        for row in pairs.table(orig, orig, orig):
            for k in ("delta", "low", "high", "repeat"):
                self.assertIn(row[k], (0, None))
        self.assertIn("12/12 identical", pairs.run(dev, dev, dev))
        self.assertIn("Control change", pairs.run(dev, dev, dev))
        with self.assertRaises(ValueError):
            pairs.run(dev, DATA / "ladder-5v5.json")
        with self.assertRaises(ValueError):
            pairs.run(dev, dev, DATA / "ladder-1v0.json")

    def test_locate_requires_local_observations(self):
        self.assertEqual([pairs.starts_at(i) for i in range(7)], [0, 3, 7, 10, 13, 17, 20])
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Optional NumPy for physical tapes")
        first = dict(ticks=np.zeros((24, 1)), commands=np.zeros((7, 1)), wrists=np.zeros((24, 1, 1)))
        later = {k: v.copy() for k, v in first.items()}
        later["commands"][5] = 1
        later["ticks"][14] = 2
        later["wrists"] = later["wrists"][:20]
        self.assertEqual(pairs.changes(first, later), dict(commands=17, wrists=None, ticks=14))
        with self.assertRaisesRegex(ValueError, "local directories"):
            pairs.locate(DATA / "s5-dev.json", DATA / "s5-dev.json")

    def test_entry_id_does_not_hide_a_shift_with_the_same_decisions(self):
        import copy

        source = compare.read(DATA / "s5-dev.json")["legs"][0]
        same = copy.deepcopy(source)
        same["players"][0]["brain"] = "a" * 64
        self.assertNotEqual(source, same)
        self.assertEqual(pairs.comparable_leg(source), pairs.comparable_leg(same))
        for key in ("decisions", "observations"):
            different = copy.deepcopy(same)
            different["players"][0][key] = "b" * 64
            self.assertNotEqual(pairs.comparable_leg(source), pairs.comparable_leg(different))
        same["metrics"][0]["wallTicks"] += 1
        self.assertNotEqual(pairs.comparable_leg(source), pairs.comparable_leg(same))
