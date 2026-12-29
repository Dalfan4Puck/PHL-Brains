"""Check the multi-format practice set without a game or numerical dependencies."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phl_brains.ctu import cli, compare
from progress import build, practice


class TestPractice(unittest.TestCase):
    def test_schedule_matches_the_published_sets(self):
        self.assertEqual(len(practice.MODES), 10)
        records = practice.records(practice.MODES)
        self.assertEqual(sum(len(item["legs"]) for _, item in records.values()), 120)
        self.assertEqual(len(set(path for path, _ in records.values())), 10)
        for mode, (path, item) in records.items():
            with self.subTest(mode=mode):
                self.assertNotIn(path.stem, ("s5-control", "s5-test"))
                self.assertFalse(path.stem.startswith("ladder-"))
                self.assertEqual(len(item["legs"]), 12)
                self.assertEqual(item["spec"]["frames"], 360 if item["spec"]["solo"] else 900)
                self.assertEqual(item["spec"]["mode"], mode)
                self.assertEqual(item["spec"]["brains"], [cli.entry(n).digest for n in ("edge", "rush")])
        page = practice.card(records, published=True)
        self.assertEqual(page.count("?run="), 10)
        self.assertEqual((build.ROOT / "practice.md").read_bytes(), (page + "\n").encode("utf-8"))

    def test_alternate_schedules_and_short_ladders_do_not_qualify(self):
        for key, mode in [("s5-test", "5v5"), ("ladder-1v0", "1v0"), ("ladder-1v1", "1v1")]:
            doc = compare.read(practice.DATA / (key + ".json"))
            with self.assertRaises(ValueError):
                practice.validate(doc["spec"], mode)
        with self.assertRaisesRegex(ValueError, "practice starts"):
            row = next(r for r in build.ledger() if r["id"] == "ladder-1v1")
            build.record(dict(row, stage="practice"), doc)
        with self.assertRaises(ValueError):
            practice.schedule("../escape")
        with self.assertRaises(ValueError):
            practice.manifest((), ["5v5", "5v5"], "B1692")

    def test_view_and_compare_are_read_only(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            modes = ["1v0", "2v2-g", "5v5"]
            for mode in modes:
                (root / mode).mkdir()
                shutil.copyfile(
                    practice.DATA / (practice.archive(mode) + ".json"), root / mode / "result.json"
                )
            before = set(root.rglob("*"))
            page = practice.report(modes, root, root)
            self.assertEqual(page.count("12/12 identical"), len(modes))
            self.assertEqual(page.count("scorecard.md"), len(modes))
            self.assertNotIn("s5-test", page)
            self.assertEqual(before, set(root.rglob("*")))
            path = root / "5v5" / "result.json"
            other = json.loads(path.read_bytes())
            other["spec"]["environment"]["python"] = "3.12.0"
            path.write_text(json.dumps(other), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Mixed"):
                practice.report(modes, root)

            # A forged opponent is rejected by the per-shift check before
            # the multi-format environment check is reached.
            other["spec"]["brains"][1] = cli.entry("house").digest
            path.write_text(json.dumps(other), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Wrong player or side"):
                practice.report(modes, root)

    def test_runner_routes_both_sides_with_saved_tapes_and_audit(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve() / "results"    # Windows may give a short name
            modes = ["1v0-g", "3v2-g", "5v5"]
            # Substitute the platform variable in this module alone.
            with (
                patch.object(practice, "os") as system,
                patch.object(cli, "numerics"),
                patch.object(practice.series, "cached_version"),
                patch.object(practice.series.install, "installed"),
                patch.object(practice.series, "play") as play,
                patch.object(practice.series, "audit") as audit,
                patch("builtins.print"),
            ):
                system.name = "nt"
                practice.play(root, modes, "edge", "rush", "B1692", False)
                self.assertEqual(play.call_count, 3)
                self.assertEqual(audit.call_count, 3)
                for i, mode in enumerate(modes):
                    args, kwargs = play.call_args_list[i]
                    self.assertEqual(args[1:3], practice.schedule(mode))
                    self.assertEqual(args[3], root / mode)
                    self.assertEqual(kwargs, dict(mode=mode, traces=True, tapes=True, resume=False))
                    self.assertEqual(audit.call_args_list[i].args[0], args[3])
                with self.assertRaisesRegex(ValueError, "Choose a new"):
                    practice.play(root, modes, "edge", "rush", "B1692", False)
                with self.assertRaisesRegex(ValueError, "original"):
                    practice.play(root, modes, "house", "rush", "B1692", True)
                with self.assertRaisesRegex(ValueError, "original"):
                    practice.play(root, modes[::-1], "edge", "rush", "B1692", True)
                (root / modes[0]).mkdir()
                practice.play(root, modes, "edge", "rush", "B1692", True)
                self.assertTrue(play.call_args_list[3].kwargs["resume"])
                self.assertFalse(play.call_args_list[4].kwargs["resume"])
