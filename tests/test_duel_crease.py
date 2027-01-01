"""Regression checks for the paired crease film."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from research.duel import creasereel
except ModuleNotFoundError as e:
    if e.name not in ("numpy", "torch"):
        raise
    creasereel = None


@unittest.skipIf(creasereel is None, "needs film packages")
class TestCreaseFilm(unittest.TestCase):
    def test_rebuild_uses_the_public_archive_api(self):
        from types import SimpleNamespace
        from research.duel import recount, film, breakout

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            a = SimpleNamespace(from_tapes=base, slot=base / "records", cache=base / "cache")

            def collect(root, folder, tags, checks):
                folder.mkdir()
                for tag in tags:
                    recount.write(folder, tag + "All.json", dict(byStart={}))

            with (
                patch.object(recount, "recount", side_effect=collect),
                patch.object(breakout, "audit", return_value=dict(rows=[])),
                patch.object(film, "cache"),
                patch.object(recount.prefix, "check", return_value=[dict(pair=i) for i in range(152)]),
                patch.object(recount.compare, "report", return_value=dict(all={})),
            ):
                creasereel.prepare(a)
                self.assertTrue((a.slot / "netcover.csv").is_file())
                self.assertTrue((a.slot / "netcover.json").is_file())
                for k in "GH":
                    self.assertTrue((a.cache / f"slot{k}-breakout.json").is_file())
                with self.assertRaises(FileExistsError):
                    creasereel.prepare(a)

    def test_order(self):
        self.assertEqual(creasereel.lessonboard.match(creasereel.STUDY), ("slotG", "slotH"))
        names = [row[0] for row in creasereel.PLAYS]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(0 <= row[1] < 6 for row in creasereel.PLAYS))

    def test_every_changed_goal(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(creasereel.recount, "check_set"):
            path = Path(folder)
            keys = [k for k, *_ in creasereel.PLAYS[:3]] + ["a", "b", "other"]

            def put(tag, goals):
                book = {k: {"defender": {"ga": int(k in goals)}} for k in keys}
                (path / (tag + "All.json")).write_text(json.dumps(dict(byStart=book)), encoding="utf8")

            put("slotG", keys[:5])
            put("slotH", keys[3:5])
            creasereel.validate(path)
            put("slotH", keys[4:])
            with self.assertRaises(ValueError):
                creasereel.validate(path)
