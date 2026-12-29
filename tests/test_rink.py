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
        self.assertEqual(len(rows), 108)
        self.assertEqual(sum(int(d["check"]) for d in rows), 36)
        for d in rows:
            self.assertEqual(d["candidate"], "red" if int(d["leg"]) % 2 else "blue")
            self.assertEqual(d["check"], seen.setdefault(d["start"], d["check"]))
            for name in ["blue", "red"]:
                sha = d[name + "_sha256"]
                self.assertEqual(seen.setdefault(d[name], sha), sha)
            self.assertEqual(d["house_seed"], "43")
        self.assertEqual(sum(a[-1] for a in rink.PACKS.values()), 311105)

    def test_lines_have_separate_split_and_release(self):
        rows = rink.index(rink.LINES)
        self.assertEqual(rows, (Path(__file__).resolve().parents[1] / "examples/lines.csv").read_text())
        data = list(csv.DictReader(rows.splitlines()))
        self.assertFalse(set(rink.LINES) & set(rink.PACKS))
        self.assertEqual(set(rink.LINES) | set(rink.PACKS), set(rink.MATCHES))
        self.assertEqual(len(data), 108)
        self.assertEqual(sum(rink.spec(name)[2] for name in rink.LINES), 308992)
        for row in data:
            self.assertEqual(row["check"], str(int(row["start"] in ("D05", "D06"))))
            self.assertEqual(row[row["candidate"]], rink.MATCHES[row["pack"]][0])
        from io import BytesIO
        from unittest.mock import patch

        for name, base in [("lines-full", rink.LINES_BASE), ("pickup-duel", rink.BASE)]:
            with patch.object(rink, "urlopen", return_value=BytesIO(b"test")) as get:
                self.assertEqual(rink.download(name, 4), b"test")
                get.assert_called_once_with(f"{base}/{name}.zip", timeout=90)

    def test_retry_interruption_before_caching(self):
        import tempfile
        from http.client import IncompleteRead
        from io import BytesIO
        from unittest.mock import patch

        packet = b"example"
        name = "test-pack"
        config = (len(packet), rink.hashlib.sha256(packet).hexdigest(), 0)
        for first in (TimeoutError(), IncompleteRead(b"exam"), BytesIO(b"exam")):
            with (
                tempfile.TemporaryDirectory() as td,
                patch.dict(rink.PACKS, {name: config}),
                patch.object(rink, "urlopen", side_effect=[first, BytesIO(packet)]) as get,
            ):
                self.assertEqual(rink.verified(name, td, fetch=True), packet)
                self.assertEqual(rink.verified(name, td, fetch=True), packet)
                self.assertEqual(get.call_count, 2)
        with tempfile.TemporaryDirectory() as td, patch.dict(rink.PACKS, {name: config}):
            with patch.object(rink, "urlopen", side_effect=TimeoutError()) as get:
                with self.assertRaisesRegex(ConnectionError, "rerun --fetch"):
                    rink.verified(name, td, fetch=True)
                self.assertEqual(get.call_count, 2)
            with patch.object(rink, "urlopen", return_value=BytesIO(b"garbage")) as get:
                with self.assertRaisesRegex(ValueError, "digest"):
                    rink.verified(name, td, fetch=True)
                self.assertEqual(get.call_count, 1)
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_refuse_modified_archive(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "pickup-duel.zip").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                rink.verified("pickup-duel", td, fetch=True)
