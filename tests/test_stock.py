"""Check the public Outlet control without downloading traces or loading a game."""

import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from phl_brains.ctu import cli
    from research.teamplay import stock


@unittest.skipIf(np is None, "Install NumPy")
class StockTest(unittest.TestCase):
    def document(self, name):
        page = Path(__file__).resolve().parents[1] / "docs" / "drive" / f"stock-{name}.html"
        raw = page.read_bytes().replace(b"\r\n", b"\n")
        data = json.loads(raw.split(b'<script type="application/json" id="data">')[1].split(b"</script>")[0])
        movies = data.pop("movies")
        rival = "Gather" if name == "1v1" else "Cradle Lines"
        self.assertEqual([len(m) for m in movies], [leg["frames"] + 1 for leg in data["legs"]])
        self.assertEqual(stock.render(data, movies, "Outlet", rival), raw)
        info = dict(
            pack="stock-" + name,
            candidate="Outlet",
            opponent=rival,
            mode=data["spec"]["mode"],
            legs=json.loads(json.dumps(data["legs"])),
        )
        with patch.object(stock, "verified", side_effect=lambda *a, **kw: json.dumps(info).encode()):
            self.assertEqual(stock.metadata(name), data)
            info["legs"][1]["players"][1]["changed"] = 1
            with self.assertRaises(ValueError):
                stock.metadata(name)
        return data

    def test_lineup(self):
        self.assertEqual(stock.BRAINS["Outlet"], cli.entry("house").digest)
        self.assertEqual(stock.BRAINS["Outlet"], cli.entry("outlet").digest)
        self.assertEqual(len(set(stock.FORMATS)), 10)
        self.assertEqual(
            set(stock.ASSETS), {"stock-" + k + suffix for k in stock.FORMATS for suffix in (".json", ".zip")}
        )
        for n, h in stock.ASSETS.values():
            self.assertGreater(n, 100000)
            self.assertRegex(h, "^[a-f0-9]{64}$")

    def test_duel(self):
        d = self.document("1v1")
        a, b = stock.rows(d)
        self.assertEqual([a["who"], b["who"]], ["Outlet", "Gather"])
        self.assertEqual([a["controlTicks"], b["controlTicks"]], [2085, 5577])
        self.assertEqual([a["tracked"], b["tracked"]], [910, 2996])
        self.assertEqual([a["shots"], b["shots"], a["targets"], b["targets"]], [1, 9, 0, 4])
        self.assertTrue(all(p["teamTicks"][0] < p["teamTicks"][1] for p in d["summary"]["pairs"]))

    def test_teams_and_sides(self):
        d = self.document("5v5")
        a, b = stock.rows(d)
        f, g = stock.rows(d, forward=True)
        self.assertEqual((a["gf"], b["gf"], f["gf"], g["gf"]), (1, 0, 1, 0))
        self.assertEqual([a["transfers"], f["transfers"], b["transfers"], g["transfers"]], [12, 5, 13, 2])
        self.assertEqual((a["controlTicks"], f["controlTicks"], a["tracked"]), (4284, 2330, 1746))
        self.assertEqual([a["targets"], f["targets"]], [2, 0])
        ar, br, ab, bb = stock.rows(d, by_side=True)
        self.assertEqual(
            [ar["stockSide"], br["stockSide"], ab["stockSide"], bb["stockSide"]],
            ["red", "red", "blue", "blue"],
        )
        for k in ("gf", "ga", "transfers", "shots", "controlTicks", "ticks", "tracked", "decisions"):
            self.assertEqual(a[k], ar[k] + ab[k])
            self.assertEqual(b[k], br[k] + bb[k])

    def test_reject_bad_input(self):
        with self.assertRaises(ValueError):
            stock.metadata("5v4")
        with self.assertRaises(ValueError):
            stock.render({}, [], "<div>", "Outlet")
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                stock.metadata("1v1", tmp)
            (Path(tmp) / "stock-1v1.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                stock.metadata("1v1", tmp)
