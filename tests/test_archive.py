from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
import gzip
from http.client import IncompleteRead
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from phl_brains.__main__ import main
from phl_brains.challenge import archive
from phl_brains.challenge.data import find
from phl_brains.challenge.race import Race


class Dropped(BytesIO):
    """A chunked reply whose connection closes early."""
    def read(self, size):
        raise IncompleteRead(super().read(size))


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
            for bad, reason in ((BytesIO(b"incomplete"), "The download is incomplete."),
                                (Dropped(self.zip), "The download is incomplete."),
                                (BytesIO(self.zip+b"excess"), "Oversized replay download."),
                                (BytesIO(bytes(len(self.zip))), "mismatch for tiny.zip.")):
                with (patch.object(archive, "urlopen", return_value=bad),
                      redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err):
                    self.assertEqual(main(["data", "--pack", "1", "--dir", d]), 1)
                self.assertIn(reason, err.getvalue())
                self.assertEqual(list(Path(d).iterdir()), [])

    def test_missing_pack_names_the_folder_and_repeats_dir(self):
        with TemporaryDirectory() as d, patch.object(archive, "_part", return_value=self.part):
            folder = Path(d) / "my packs"
            hint = f"Missing {folder / 'tiny.zip'}. Get it with python -m phl_brains data --pack 7"
            for default, message in ((archive.DEFAULT, f'{hint} --dir "{folder.as_posix()}"'), (folder, hint)):
                with patch.object(archive, "DEFAULT", default), self.assertRaises(ValueError) as caught:
                    next(archive.blocks(7, str(folder)))
                self.assertEqual(str(caught.exception), message)

    def test_blocks_read_one_whole_game(self):
        game = self.part["games"][0]
        # G000 is in the list but not in the file, so opening it would fail.
        listed = dict(self.part, games=[{**game, "id": "G000"}, game])
        longer = dict(self.part, games=[{**game, "frames": 91}])
        with TemporaryDirectory() as d:
            (Path(d)/"tiny.zip").write_bytes(self.zip)
            with patch.object(archive, "_part", return_value=listed):
                self.assertEqual([b.offset for b in archive.blocks(1, d, game="G001")], [0, 45])
                with self.assertRaisesRegex(ValueError, "G002 is outside pack 1"):
                    next(archive.blocks(1, d, game="G002"))
            with (patch.object(archive, "_part", return_value=longer),
                  self.assertRaisesRegex(ValueError, "frame count")):
                list(archive.blocks(1, d))

    def test_data_checks_every_number_before_a_download(self):
        with (patch.object(archive, "fetch") as fetch, redirect_stdout(StringIO()) as out,
              redirect_stderr(StringIO()) as err):
            self.assertEqual(main(["data", "--list"]), 0)
            self.assertEqual(main(["data", "--pack", "1", "99"]), 1)
        fetch.assert_not_called()
        self.assertEqual([line.split()[:2] for line in out.getvalue().splitlines()][12:14],
                         [["13", "dev"], ["14", "test"]])
        self.assertEqual(err.getvalue(), "Unknown pack. See python -m phl_brains data --list\n")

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


class Races(unittest.TestCase):
    """Cut one training race out of a made-up game."""
    @classmethod
    def setUpClass(cls):
        cls.clip = find("E01-01")
        cls.roster = tuple((1 if i<5 else -1, hand, int(i%5==4)) for i, hand in enumerate(cls.clip.hands))

    def shift(self, *edits, rows=None, **change):
        rows = json.loads(json.dumps(rows or self.clip.packed))
        for tick, who, column, value in edits:
            rows[tick][who][column] = value
        return replace(archive.Block("G001", "train", "1572", 2, 0, 1, self.roster, rows), **change)

    def cut(self, *shifts, **options):
        with patch.object(archive, "blocks", return_value=shifts):
            return list(archive.races(1, **options))

    def test_every_filter_on_both_sides(self):
        # A row is the puck, then ten players. Columns 19, 23 and 24 are fallen, enters and exits.
        me, rival = 1+self.clip.focus, 7
        x, z = self.clip.packed[30][me][:2]
        away = lambda mm: [(30, 0, 0, x+mm), (30, 0, 2, z)]
        speed = lambda mm: [(30, 0, 3, 0), (30, 0, 5, mm)]
        # Move the goalie to the skater's own start, so that only the goalie rule can refuse.
        goalie = lambda who, touch: [(30, who, 0, x), (30, who, 1, z), (48, me, 23, 1-touch), (48, who, 23, touch)]
        for name, bad, good in (
                ("contact", [(48, me, 23, 0)], []), ("two skaters", [(48, rival, 23, 1)], [(48, rival, 24, 1)]),
                ("our goalie", goalie(5, 1), goalie(5, 0)), ("their goalie", goalie(10, 1), goalie(10, 0)),
                ("height", [(48, 0, 1, 721)], [(48, 0, 1, 720)]),
                ("fell early", [(0, me, 19, 1)], [(0, rival, 19, 1)]),
                ("fell late", [(48, me, 19, 1)], [(49, me, 19, 1)]),
                ("clear from", [(29, rival, 23, 1)], [(28, rival, 23, 1)]),
                ("clear until", [(47, me, 24, 1)], []),
                ("near", away(2000), away(2001)), ("far", away(19000), away(18999)),
                ("fast", speed(29001), speed(29000))):
            with self.subTest(name):
                self.assertEqual(self.cut(self.shift(*bad)), [])
                self.assertEqual(len(self.cut(self.shift(*good))), 1)
        self.assertEqual(self.cut(self.shift(roster=self.roster[:9])), [])

    def test_races_are_counted_per_game_and_never_overlap(self):
        first = self.cut(self.shift())[0]
        self.assertEqual(first, replace(self.clip, id="G001-001"))
        shifts = self.shift(), self.shift(shift=3), self.shift(game="G002")
        self.assertEqual([c.id for c in self.cut(*shifts)], ["G001-001", "G001-002", "G002-001"])
        self.assertEqual([c.id for c in self.cut(*shifts, per_game=1)], ["G001-001", "G002-001"])
        twice = self.shift(rows=self.clip.packed*2)
        self.assertEqual(len(self.cut(twice)), 2)
        self.assertEqual(len(self.cut(twice, per_game=1)), 1)
        # A second contact 42 ticks later falls inside the first race.
        self.assertEqual(len(self.cut(self.shift(rows=self.clip.packed[:49] + self.clip.packed[7:]))), 1)
        with self.assertRaises(ValueError):
            self.cut(self.shift(), per_game=0)

    def test_find_race_reads_only_its_game(self):
        with patch.object(archive, "blocks",
                          side_effect=lambda n, folder, game: [self.shift(game=game)]) as source:
            self.assertEqual(archive.find_race("G121-001", "packs").id, "G121-001")
            source.assert_called_once_with(13, "packs", game="G121")
            with self.assertRaisesRegex(ValueError, "Unknown recent race G001-002"):
                archive.find_race("G001-002")
            source.reset_mock()
            with self.assertRaisesRegex(ValueError, "Unknown recent race G999-001"):
                archive.find_race("G999-001")
            source.assert_not_called()
