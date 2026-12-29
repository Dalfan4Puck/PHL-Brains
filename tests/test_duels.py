"""Keep practice recording, public results and motion clips together."""

import unittest

from examples.release import duels
from phl_brains.ctu import compare
from progress import change, roster


class FrozenDuel(unittest.TestCase):
    def test_same_game(self):
        doc, recording = change.load(duels.FILM)
        compare.compare(duels.CRADLE, duels.FILM)
        self.assertEqual(len(recording), 36)
        brain, opponent = doc["spec"]["brains"]
        self.assertEqual([roster.labels()[k] for k in (brain, opponent)], ["Film", "Gather"])
        result = duels.measure(doc)
        self.assertEqual(result["shifts"], 36)
        self.assertEqual(result["kept"], doc["summary"]["common"][0]["counts"]["kept"])
        self.assertLessEqual(result["placed"], result["on_frame"])
        self.assertLessEqual(result["fast_placed"], result["fast_on"])
        for name, col in (("shots", "shots"), ("placed", "placed"), ("on_frame", "targets")):
            self.assertEqual(result[name], sum(
                leg["metrics"][(j % 2) * 5][col] for j, leg in enumerate(doc["legs"])
            ))

    def test_original(self):
        result = duels.measure(compare.read(duels.CRADLE))
        self.assertEqual(result["goals"], (1, 2))
        self.assertEqual(result["control_wins"], 16)
        self.assertEqual((result["fast_on"], result["on_frame"], result["shots"]), (1, 8, 22))

    def test_short_sample(self):
        doc = compare.read(duels.CRADLE)
        with self.assertRaises(ValueError):
            duels.measure({**doc, "legs": doc["legs"][:2]})


if __name__ == "__main__":
    unittest.main()
