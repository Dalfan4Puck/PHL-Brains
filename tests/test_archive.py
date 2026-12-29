from dataclasses import replace
from hashlib import sha256
import gzip
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from phl_brains.challenge import archive
from phl_brains.challenge.data import find
from phl_brains.challenge.race import Race


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clip = find("E01-01")
        roster = [[1 if i<5 else -1, hand, int(i%5==4)] for i,hand in enumerate(clip.hands)]
        cls.pieces = [dict(shift=2, offset=i, period=1, roster=roster, frames=clip.packed[i:i+45])
                      for i in (0,45)]
        data = b"".join(json.dumps(b).encode()+b"\n" for b in cls.pieces)
        s = BytesIO()
        with ZipFile(s, "w") as bundle:
            bundle.writestr("G001.jsonl.gz", gzip.compress(data))
        cls.zip = s.getvalue()
        cls.part = {"file": "tiny.zip", "bytes": len(cls.zip), "sha256": sha256(cls.zip).hexdigest(),
                    "split":"train", "games":[{"id": "G001", "build": "1572", "frames":90}]}

    def test_download_cache_checksums_and_windows(self):
        with TemporaryDirectory() as d, patch.object(archive, "_part", return_value=self.part):
            with patch.object(archive, "urlopen", return_value=BytesIO(self.zip)) as request:
                path = archive.fetch(1, d)
                self.assertEqual(archive.fetch(1, d), path)
                request.assert_called_once()
            chunks = list(archive.blocks(1, d))
            self.assertEqual([c.offset for c in chunks], [0,45])
            self.assertTrue(chunks[0].five_on_five)
            self.assertEqual(len(list(chunks[1].frames())),45)
            crops = list(archive.races(1, d))
            self.assertEqual(len(crops), 1)
            self.assertEqual(crops[0].packed, find("E01-01").packed)
            Race.load(crops[0])
            with patch.object(archive, "blocks", return_value=[chunks[0], replace(chunks[1], shift=3)]):
                self.assertEqual(list(archive.races(1, d)), [])
            with patch.object(archive, "blocks", return_value=[chunks[0], replace(chunks[1], game="G002")]):
                self.assertEqual(list(archive.races(1, d)), [])
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                next(archive.blocks(1, d))
            with self.assertRaises(ValueError):
                archive.fetch(1, d)

    def test_bad_transfer_never_installs(self):
        with TemporaryDirectory() as d, patch.object(archive, "_part", return_value=self.part):
            for bad in (b"incomplete", self.zip+b"excess"):
                with patch.object(archive, "urlopen", return_value=BytesIO(bad)):
                    with self.assertRaises(ValueError):
                        archive.fetch(1, d)
                self.assertEqual(list(Path(d).iterdir()), [])

    def test_catalog_separates_games(self):
        parts = archive.catalog()["packs"]
        entries = [game for part in parts for game in part["games"]]
        self.assertEqual(len(parts), 15)
        self.assertEqual([p["split"] for p in parts], ["train"]*12 + ["dev"] + ["test"]*2)
        self.assertEqual(len({e["id"] for e in entries}),150)
        self.assertEqual(len({e["sha256"] for e in entries}),150)
        self.assertTrue(all(e["frames"] >= 26000 and e["periods"] >= 3 and
                            e["five_on_five"] >= .96*e["frames"] for e in entries))
        self.assertEqual([p["pack"] for p in parts], list(range(1, 16)))
        with self.assertRaises(ValueError):
            archive.fetch(16)
