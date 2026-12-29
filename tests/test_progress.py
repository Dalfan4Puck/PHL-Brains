"""Check the public evidence without a game install, PyTorch or network calls."""

import csv
import gzip
import json
import unittest
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

from phl_brains.ctu import compare, drills
from progress import build, collect


class TestProgress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {row["id"]: row for row in build.ledger()}
        cls.row = cls.rows["ladder-1v0"]
        cls.doc = compare.read(build.DATA / "ladder-1v0.json")
        cls.frames = json.loads(gzip.decompress((build.DATA / "ladder-1v0.json.gz").read_bytes()))

    def test_human_census_is_training_only(self):
        builds, raw = build.public_humans()
        rows = list(csv.DictReader(StringIO(raw.decode())))
        self.assertEqual(len(rows), 240)
        self.assertEqual(len({s["game"] for s in rows}), 120)
        self.assertEqual({g: v["games"] for g, v in builds.items()}, {"B1572": 58, "B1692": 62})
        self.assertEqual(sum(int(x["sample_frames"]) for x in rows), 3484735 * 2)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["game"], b["game"])
            self.assertEqual(a["unresolved"], b["unresolved"])
            self.assertLessEqual(float(a["unresolved"]), float(a["free"]))

    def test_complete_ladder_and_starter_names(self):
        for mode, _, _ in drills.LADDER:
            key = "ladder-" + mode
            doc = compare.read(build.DATA / (key + ".json"))
            run = build.record(self.rows[key], doc)
            self.assertEqual(run["mode"], mode)
            self.assertEqual(run["entries"], ["edge", "rush"])
            self.assertEqual(run["cap"], 12)
            self.assertEqual(run["shifts"], 2 * len(run["pairs"]))
        with self.assertRaisesRegex(ValueError, "digest"):
            build.record(dict(self.row, candidate="Rush"), self.doc)
        with self.assertRaisesRegex(ValueError, "schedule"):
            build.record(dict(self.row, stage="public test"), self.doc)

    def test_verify_export_rejects_malformed_data(self):
        # A local change to the house must not prevent a contributor testing
        # the record format. The release check verifies the real runner hash.
        with patch.object(collect.series, "revision", return_value=self.doc["spec"]["runner"]):
            collect.verify(self.doc, self.frames)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                collect.verify(self.doc, self.frames[:-1])
            with self.assertRaisesRegex(ValueError, "tracking"):
                collect.verify(self.doc, [self.frames[0][1:], *self.frames[1:]])
            short = deepcopy(self.frames)
            short[0][0][0] = True
            with self.assertRaisesRegex(ValueError, "coordinate"):
                collect.verify(self.doc, short)
            bad = deepcopy(self.doc)
            bad["summary"]["goals"][0] += 1
            with self.assertRaisesRegex(ValueError, "Counters"):
                collect.verify(bad, self.frames)
            bad = deepcopy(self.doc)
            bad["spec"]["tapes"] = False
            with self.assertRaisesRegex(ValueError, "complete official"):
                collect.verify(bad, self.frames)

    def test_solo_replays_and_opposite_sides(self):
        run = build.record(self.row, self.doc)
        self.assertTrue(run["solo"])
        goals = [e for e in run["shots"] if e["result"] == "goal"]
        self.assertEqual([(e["shift"], e["actor"]) for e in goals], [(2, 0), (3, 1)])
        table = list(csv.DictReader(StringIO(build.summary_csv([run]).decode())))
        self.assertEqual([row["conceded"] for row in table], ["", ""])
        row = self.rows["s5-dev"]
        doc = compare.read(build.DATA / "s5-dev.json")
        r = build.record(row, doc)
        for team in (0, 1):
            subset = [s for s in r["shots"] if s["target"] and s["actor"] == team]
            self.assertEqual(len(subset), r["teams"][team]["targets"])
        shot = r["shots"][-1]
        self.assertEqual((shot["shift"], shot["actor"], shot["result"]), (11, 0, "goal"))
        self.assertLess(shot["xy"][0], 0)
        bad = deepcopy(doc)
        bad["summary"]["teams"][0]["targets"] += 1
        with self.assertRaisesRegex(ValueError, "Shot map"):
            build.record(row, bad)

    def test_replay_preserves_measurements_and_safe_links(self):
        raw = build.film(self.doc, self.frames, self.row).decode()
        self.assertIn("requested.get('shift')", raw)
        self.assertIn("requested.get('time')", raw)
        self.assertIn("../index.html?run=ladder-1v0", raw)
        self.assertIn("A · Edge", raw)
        self.assertIn("B · Rush", raw)
        data = raw.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(data), dict(self.doc, movies=self.frames))
        for key, value in [("candidate", "<script>"), ("opponent", 'a"b'), ("id", "../x")]:
            with self.assertRaises(ValueError):
                build.film(self.doc, self.frames, dict(self.row, **{key: value}))

    def test_export_matches_the_catalog(self):
        raw = (build.SITE / "results.js").read_text(encoding="utf8")
        self.assertNotIn("<", raw)
        payload = json.loads(raw.removeprefix("window.PHL_RESULTS=").rstrip(";\n"))
        self.assertIn(payload["featured"], self.rows)
        self.assertEqual([r["id"] for r in payload["runs"]], list(self.rows))
        for r in payload["runs"]:
            key = r["id"]
            doc = compare.read(build.DATA / (key + ".json"))
            frames = json.loads(gzip.decompress((build.DATA / (key + ".json.gz")).read_bytes()))
            self.assertEqual(build.record(self.rows[key], doc, frames), r)
            self.assertTrue((build.SITE / "film" / (key + ".html")).is_file())

    def test_controls_and_published_comparison_links(self):
        raw = (build.SITE / "results.js").read_text(encoding="utf8")
        data = json.loads(raw.removeprefix("window.PHL_RESULTS=").rstrip(";\n"))
        pairs = data["comparisons"]
        self.assertTrue(any(c["first"] == "s5-dev" and c["second"] == "s5-control" for c in pairs))
        with (build.ROOT / "changes.csv").open(encoding="utf8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual({r["second"] for r in rows}, {c["second"] for c in pairs})
        for c in pairs:
            self.assertTrue((build.SITE / c["page"]).is_file())
            self.assertTrue((build.ROOT / c["report"]).is_file())
            first, second = [build.DATA / (c[key] + ".json") for key in ("first", "second")]
            compare.compare(first, second)
            measures = [row for row in rows if row["second"] == c["second"]]
            self.assertTrue(
                {"margin", "unresolved", "control", "consistency", "quality", "targetShare"}
                <= {v["measure"] for v in measures}
            )
            for x in measures:
                self.assertLessEqual(int(x["usable"]), int(x["starts"]))
                if x["change"]:
                    self.assertAlmostEqual(float(x["change"]), float(x["candidate"]) - float(x["baseline"]))
                if x["omitLow"]:
                    self.assertLessEqual(float(x["omitLow"]), float(x["omitHigh"]))
