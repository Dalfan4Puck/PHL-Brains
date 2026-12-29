"""The two-rink viewer uses official measurements and reviewed coordinates."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phl_brains.ctu import compare
from progress import change, collect, practice


class TestChange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = practice.DATA / "s5-dev.json"
        cls.repeat = practice.DATA / "s5-control.json"
        cls.snapshot = compare.read(cls.dev)

    def setUp(self):
        # Keep archive tests usable while testing a local policy or tool edit.
        active = patch.object(collect.series, "revision", return_value=self.snapshot["spec"]["runner"])
        active.start()
        self.addCleanup(active.stop)

    def test_example_is_identified_in_the_paired_viewer(self):
        data = change.field(practice.DATA / "team-1v1-g.json", practice.DATA / "stride-1v1.json")
        self.assertFalse(data["repeat"])
        self.assertEqual(data["players"], ["Edge", "Stride", "Rush"])
        self.assertEqual(data["shifts"][7]["changed"], 498)

    def test_only_two_shifts_change_positions_on_the_same_clock(self):
        data = change.field(self.dev, self.repeat)
        self.assertTrue(data["repeat"])
        self.assertEqual(data["players"], ["Edge", "Edge", "Rush"])
        self.assertEqual(
            [(i + 1, x["changed"]) for i, x in enumerate(data["shifts"]) if x["changed"] is not None],
            [(2, 541), (8, 656)],
        )
        for j, row in enumerate(data["shifts"]):
            l, r = row["pair"]
            before, after = (base64.b64decode(v["packed"], validate=True) for v in (l, r))
            self.assertEqual(len(before), 86 * (l["n"] + 1))
            first = row["changed"]
            if first is None:
                self.assertEqual(before, after)
            else:
                i = 86 * first
                self.assertEqual(before[:i], after[:i])
                self.assertNotEqual(before[i : i + 86], after[i : i + 86])
            leg = self.snapshot["legs"][j]
            self.assertEqual(l["goal"], leg["goal"] * (-1 if j % 2 else 1))
            self.assertEqual(l["blade"], leg["metrics"][(j % 2) * 5]["controlTicks"] / 100)

    def test_identical_solo_and_mismatched_opponents(self):
        p = practice.DATA / "skills-1v0-g.json"
        d = change.field(p, p)
        self.assertTrue(d["solo"])
        self.assertTrue(all(x["changed"] is None for x in d["shifts"]))
        self.assertEqual(sum(bool(r) for r in d["shifts"][0]["pair"][0]["roles"]), 2)
        self.assertEqual(change.first_difference([[1]], [[1], [1]]), 1)
        with self.assertRaises(ValueError):
            change.field(self.dev, p)

    def test_embedded_script_and_style_are_hashed_and_inputs_stay_private(self):
        with TemporaryDirectory() as path:
            target = Path(path) / "test.html"
            change.write(self.dev, self.repeat, target)
            content = target.read_text(encoding="utf8")
            for tag in ("script", "style"):
                raw = content.split("<" + tag + ">", 1)[1].split("</" + tag + ">", 1)[0]
                self.assertIn("'sha256-" + change.digest(raw) + "'", content)
            data = json.loads(content.split('id="archive">', 1)[1].split("</script>", 1)[0])
            self.assertEqual(
                set(data),
                {"comparison", "shifts", "mode", "build", "solo", "repeat", "players", "schedule"},
            )
            self.assertNotIn(str(practice.DATA), content)
            self.assertNotIn(self.snapshot["spec"]["brains"][0], content)
            self.assertNotIn("red.jsonl", content)
            with self.assertRaises(ValueError):
                change.write(self.dev, self.repeat, target)
