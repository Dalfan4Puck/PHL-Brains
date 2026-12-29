import base64
import csv
import json
import struct
import unittest
from collections import Counter

from progress import build, study, windows

try:
    import numpy as np
except ImportError:
    np = None


class TestSimilarStarts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result, cls.movies = windows.read()
        with (windows.ROOT / "windows.csv").open(encoding="utf8", newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_no_future_split_or_same_schedule_overlap(self):
        self.assertEqual(len(self.rows), 1488)
        self.assertEqual(len({r["game"] for r in self.rows}), 62)
        self.assertEqual(Counter(r["stage"] for r in self.rows), {"development": 372, "public test": 1116})
        self.assertEqual(self.result["development"]["ranges"]["placement"]["n"], 58)
        self.assertEqual(self.result["public test"]["frames"], 861532)
        self.assertTrue(all(6 <= windows.games()[r["game"]] <= 12 for r in self.rows))
        for bad in (
            [],
            self.rows[:-1],
            self.rows + [self.rows[0]],
            [dict(self.rows[0], game="G121")] + self.rows[1:],
            [dict(self.rows[0], interval=self.rows[1]["interval"], frame=self.rows[1]["frame"])]
            + self.rows[1:],
        ):
            with self.assertRaises(ValueError):
                windows.summarize(bad)

    def test_no_crossing_start_or_opportunity_counts(self):
        data = json.loads(
            (build.SITE / "results.js")
            .read_text(encoding="utf8")
            .removeprefix("window.PHL_RESULTS=")
            .rstrip(";\n")
        )
        self.assertEqual(data["windows"], self.result)
        full = [r for r in data["runs"] if r["stage"] in windows.PUBLIC and r["game"] == windows.BUILD]
        self.assertGreaterEqual(len(full), 1)
        for run in full:
            for q in run["pairs"]:
                filename = build.SITE / "study" / (run["id"] + "-" + q["start"] + ".html")
                raw = filename.read_text(encoding="utf8")
                package = raw.split('id="archive">', 1)[1].split("</script>", 1)[0]
                self.assertNotIn("<", package)
                d = json.loads(package)
                self.assertEqual(d["start"], q["start"])
                self.assertEqual(d["stage"], run["stage"])
                film = self.movies[d["start"]]
                self.assertEqual(d["game"], film["game"])
                self.assertEqual(d["other"]["packed"], study.encode(film["track"]))
                self.assertEqual(d["other"]["n"], len(film["track"]) - 1)
                for t in [d["other"], *d["plays"]]:
                    raw = base64.b64decode(t["packed"], validate=True)
                    self.assertEqual(len(raw), 86 * (t["n"] + 1))
                    self.assertEqual(sum(e["kind"] == "pass" for e in t["events"]), t["passes"])
                    self.assertEqual(
                        sum(e["kind"] == "handle" and e["kept"] for e in t["events"]), t["kept"]
                    )
                    self.assertLessEqual(t["placed"], t["targets"])

    def test_signed_coordinates_round_trip(self):
        frames = [[0] * 40 + [-4520, -1, 129]] * 6
        self.assertEqual(
            [list(f) for f in struct.iter_unpack("<43h", base64.b64decode(study.encode(frames)))], frames
        )

    @unittest.skipUnless(np is not None, "Optional NumPy reference extraction")
    def test_earlier_outcomes_never_define_distance(self):
        # Same-category alternatives must not reuse a previous clip. A
        # superficially closer member of another class must not be used.
        pool = (
            np.array([[0], [0], [0], [5]]),
            np.array([0, 0, 1, 0]),
            np.array([0] * 4),
            np.array([33, 43, 951, 1000]),
        )
        want = (np.array([[0], [0]]), np.array([0, 0]))
        selected = windows.choose(pool, want, ["D01", "D02"])
        self.assertEqual(selected, {"D01": (0, 33, 0), "D02": (0, 1000, 25)})
        with self.assertRaises(ValueError):
            windows.choose(pool, (np.array([[0]]), np.array([2])), ["D01"])

    @unittest.skipUnless(np is not None, "Optional NumPy reference extraction")
    def test_start_features_are_causal_and_color_symmetric(self):
        from phl_brains.ctu.geometry import blade
        from phl_brains.ctu.openings import schedule

        example = schedule(["D03"])[0]
        f = example.f[-1, 4:10].copy()
        b = example.b[-1]
        player = np.zeros((10, 20), "f")
        player[:, :2] = b[:, [4, 6]]
        player[:, 2:4] = b[:, [11, 13]]
        player[:, 7:10] = blade(b)[0]
        before = windows.geometry(f[None], player[None])
        rev = np.roll(player, 5, axis=0)
        rev[:, [0, 1, 2, 3, 7, 9]] *= -1
        flipped = f.copy()
        flipped[[0, 2, 3, 5]] *= -1
        after = windows.geometry(flipped[None], rev[None])
        for u, v in zip(before, after, strict=True):
            np.testing.assert_array_equal(u, v)
        p = np.repeat(f[None], 60, axis=0)
        people = np.repeat(player[None], 60, axis=0)
        pool = windows.candidates([(p, people)])
        p[34:, 1] = 3
        truncated = windows.candidates([(p, people)])
        self.assertEqual(len(truncated[-1]), 1)
        np.testing.assert_array_equal(pool[0][0], truncated[0][0])
