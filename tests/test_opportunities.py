"""Check that paired logs always follow the candidate rather than a fixed color."""

import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phl_brains import blank
from phl_brains.ctu import cli
from progress import opportunities as op


class TestOpportunity(unittest.TestCase):
    def test_counterfactual_sides_and_first_change(self):
        first = cli.entry("edge")
        other = cli.entry("rush")
        second = cli.entry(str(Path(__file__).resolve().parents[1] / "examples/stride.brain.json"))
        spec = dict(traces=True, brains=[first.digest, other.digest], solo=False)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            legs = [dict(start="D01", frames=3)] * 2
            for color in ("red", "blue"):
                with gzip.open(folder / (color + ".jsonl.gz"), "wb") as fh:
                    for tick in range(3):
                        sample = blank()
                        sample["time"] = tick / 30
                        sample["speed"] = 1.1
                        sample["wall.distance"] = 0.8 if color == "blue" and tick == 1 else 5
                        fh.write(json.dumps(sample).encode() + b"\n")
            with (
                patch.object(op.compare, "read", return_value=dict(spec=spec, legs=legs)),
                patch.object(op.series, "load_receipt", return_value=dict(directory=".", result=legs[0])),
            ):
                rows = list(op.changes(folder, first, second))
                self.assertEqual([x["side"] for x in rows], ["red", "blue"])
                self.assertIsNone(rows[0]["first"])
                self.assertEqual((rows[1]["first"], rows[1]["controls"]), (1, dict(pivot=1)))
                self.assertIn("1 of 6", op.report(rows))
                self.assertIn("0.03 s", op.report(rows))
                self.assertNotIn(str(folder), op.report(rows))
                spec["solo"] = True
                self.assertIn("0 of 3", op.report(op.changes(folder, first, second)))
                with self.assertRaises(ValueError):
                    list(op.changes(folder, other, second))
                spec["traces"] = False
                with self.assertRaises(ValueError):
                    list(op.changes(folder, first, second))

    def test_only_the_slow_rail_exit_changes(self):
        first = cli.entry("edge")
        second = cli.entry(str(Path(__file__).resolve().parents[1] / "examples/stride.brain.json"))
        for speed, distance, affected in [
            (0.8, 0.5, True),
            (2.1, 0.5, False),
            (0.8, 2.1, False),
            (1.8, 1.2, False),
        ]:
            state = blank()
            state["speed"] = speed
            state["wall.distance"] = distance
            a, b = [player.step(state, (0.0,) * 8) for player in (first, second)]
            self.assertEqual(a.assigned, b.assigned)
            changed = {key for key in a.controls if a.controls[key] != b.controls[key]}
            self.assertEqual(changed, {"pivot"} if affected else set())
