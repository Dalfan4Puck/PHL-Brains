import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.release import film, web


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
