"""Check the film-to-benchmark join and the paired last-chance exercise."""

from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from research.duel import overview, smoothcheck


class TestOverview(unittest.TestCase):
    def test_frames_and_roles(self):
        meta = dict(opening="1v1-G001-375", kind="close")
        white = dict(control=90, strip=0, moves=1, gf=1, ga=0, shots=1, targets=1)
        dark = {**white, "gf": 0, "ga": 1, "control": 19, "strip": 1}
        f = dict(
            title="G001-375", kind="close", key="0000-red", data=[dict(attacking=white, defending=dark)]
        )
        starts = {"0000-red": dict(meta=meta, carrier=white, defender=dark)}
        overview.check_film([starts], [f], [0])
        g = deepcopy(f)
        g["data"][0]["attacking"]["moves"] += 1
        with self.assertRaisesRegex(ValueError, "carrier moves"):
            overview.check_film([starts], [g], [0])
        g["title"] = "G001-376"
        with self.assertRaisesRegex(ValueError, "starts"):
            overview.check_film([starts], [g], [0])

    def test_one_track_each(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shots.html"
            doc = dict(panels=[{}], names=["A", "B"])
            info = '<script type="application/json" id="payload">' + json.dumps(doc) + "</script>"

            def tape(k):
                return f'<script type="application/octet-stream" id="track-0-{k}">aA==</script>'

            path.write_text(info + tape(0) + tape(1))
            packet, clips = overview.recordings(path)
            self.assertEqual((doc, 2), (packet, len(clips)))
            for extra in (tape(0), tape(1), tape(2), ""):
                path.write_text(info + tape(0) + extra + (tape(1) if extra == tape(1) else ""))
                with self.assertRaises(ValueError):
                    overview.recordings(path)


class TestMatchedStroke(unittest.TestCase):
    def sample(self):
        return dict(
            route=np.array([[18, 1, 30], [18, 2, 31], [18, 3, 32]]),
            step=np.array([5, 4, 16]),
            side=np.zeros(3),
            translated=np.ones(3),
            scores=np.zeros((3, smoothcheck.d.N + 1, len(smoothcheck.d.FIELDS))),
            x=np.zeros((3, 9)),
        )

    def test_common_attempts(self):
        a, b = self.sample(), self.sample()
        b["scores"][0, 0, smoothcheck.d.FIELDS.index("own")] = 0.09
        b["x"][2, 1] = 0.02
        b = {k: v[[2, 1, 0]] for k, v in b.items()}
        i, j, valid = smoothcheck.match(a, b)
        np.testing.assert_array_equal(j, [2, 1, 0])
        np.testing.assert_array_equal(i, [0, 1, 2])
        np.testing.assert_array_equal(valid, [False, True, False])
        b["side"][1] = 1
        with self.assertRaisesRegex(ValueError, "opening"):
            smoothcheck.match(a, b)

    def test_practice_is_not_the_unchanged_player(self):
        s = self.sample()["scores"]
        s[:, 0, smoothcheck.d.FIELDS.index("deniedFull")] = 1
        s[:, -1] = s[:, 0]
        result = smoothcheck.measures(s)
        self.assertEqual(result["attempted"]["n"], 3 * (s.shape[1] - 2))
        self.assertEqual(result["repeat"]["deniedFull"], 3)
        self.assertEqual(result["attempted"]["deniedFull"], 0)
