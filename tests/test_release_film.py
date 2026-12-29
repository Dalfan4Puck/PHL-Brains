import json
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.release import film, web


class TestPracticeMatch(unittest.TestCase):
    def test_linked_shots(self):
        page = Path(__file__).resolve().parents[1] / "docs" / "release" / "duel.html"
        data = page.read_text(encoding="utf-8").split('<script type="application/json" id="data">')[1]
        match = json.loads(data.split("</script>")[0])
        self.assertEqual(len(match["movies"]), 8)
        self.assertEqual([leg["start"] for leg in match["legs"]], [f"D{i:02d}" for i in range(1, 5) for _ in range(2)])
        for shift, expected, speed in [(2, "keeper", 32.8), (6, "iron", 18.9), (8, "plane", 31.9)]:
            leg = match["legs"][shift - 1]
            shot, = (e for e in leg["events"] if e["event"] == "shot" and e["actor"] == 5)
            self.assertEqual((shot["result"], round(shot["speed"], 1)), (expected, speed))
            self.assertLess(shot["tick"] * 0.3, len(match["movies"][shift - 1]))


@unittest.skipUnless(np is not None, "NumPy for the shot recordings")
class TestShotFilm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = film.recordings()

    def test_every_setup(self):
        original = film.load()
        d = self.data
        np.testing.assert_array_equal(d["ids"], np.flatnonzero(original["split"][:, 1]))
        self.assertEqual(d["tape"].shape[1], len(film.COLUMNS))
        for i, r in enumerate(d["ids"]):
            obs = original["obs"][r]
            for j, name in enumerate(film.NAMES):
                track = film.clip(d, name, i)
                self.assertEqual(len(track), 44)
                expected = obs[[24, 25, 26, 15, 16, 18]]
                np.testing.assert_allclose(film.local(track)[0], expected, atol=0.001)
                tick = np.argmax(track[:, 20])
                self.assertEqual(tick, d["outcomes"][j, i, 7])
                self.assertEqual(int((track[tick, 21:] > 0).sum()), 1)
        with self.assertRaises(IndexError):
            film.clip(d, "Quick", -1)

    def test_speed_and_placement(self):
        obs = film.load()["obs"][self.data["ids"]]
        band = (obs[:, 32] >= 12) & (obs[:, 32] <= 20)
        self.assertEqual(band.sum(), 47)
        for outcome, expected in zip(self.data["outcomes"], [(26, 12, 11), (41, 12, 20), (37, 15, 18)]):
            facts = film.measure(outcome[band])
            self.assertEqual((facts["on"], facts["placed"], facts["fast_on"]), expected)

    def test_display_data(self):
        js = Path(__file__).resolve().parents[1] / "docs" / "release" / "tapes.js"
        self.assertEqual(js.read_text(encoding="ascii") == web.build(), True)
