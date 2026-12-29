import csv
import unittest
from pathlib import Path

from examples import rink


class RinkTapes(unittest.TestCase):
    def test_index(self):
        raw = rink.index()
        self.assertEqual(raw, (Path(__file__).resolve().parents[1] / "examples/rink.csv").read_text())
        seen = {}
        rows = list(csv.DictReader(raw.splitlines()))
        self.assertEqual(len(rows), 60)
        self.assertEqual(sum(int(d["check"]) for d in rows), 20)
        for d in rows:
            self.assertEqual(d["candidate"], "red" if int(d["leg"]) % 2 else "blue")
            self.assertEqual(d["check"], seen.setdefault(d["start"], d["check"]))
            for name in ["blue", "red"]:
                sha = d[name + "_sha256"]
                self.assertEqual(seen.setdefault(d[name], sha), sha)
            self.assertEqual(d["house_seed"], "43")
        self.assertEqual(sum(a[-1] for a in rink.PACKS.values()), 172788)

    def test_refuse_modified_archive(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "pickup-duel.zip").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                rink.verified("pickup-duel", td, fetch=True)
