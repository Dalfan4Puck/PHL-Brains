import unittest
from research.duel import crossfilm
from tests.test_duel_crossover import fixture


class FourFilms(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()
        self.logs = [
            {k: dict(acted=True, tick=12, early=False, same=False) for k in self.rows[0]}
            for _ in range(4)
        ]
        self.logs[1]["3"]["early"] = True
        self.logs[0]["4"]["acted"] = False
        self.logs[3]["5"]["acted"] = False

    def test_all_four_corners_and_early_inputs(self):
        for name, (c, d) in crossfilm.SKILLS.items():
            labels, pairs, picks, r = crossfilm.payload(self.rows, self.logs, name)
            self.assertEqual(r["total"], 6)
            self.assertEqual(r["keys"], ["0", "1", "2"])
            self.assertEqual(r["sets"][1]["flags"], 1)
            self.assertEqual([p["key"] for p in picks], r["keys"])
            self.assertEqual([v["opponent"] for v in r["sets"]], ["Switch", "Switch", d, c])
            self.assertEqual([v["target"] for v in r["sets"]], [d, c, c, d])
            for i, (a, b, label) in enumerate(pairs):
                role = int(r["sets"][i]["role"] == "defender")
                self.assertEqual(labels[a].split("|")[role], "Switch")
                self.assertEqual(labels[a].split("|")[1 - role], labels[b].split("|")[1 - role])
                self.assertEqual(labels[b].split("|")[role], r["sets"][i]["target"])
                self.assertIn(r["sets"][i]["opponent"], label)
            self.assertEqual(r["sets"][0]["counts"]["control"], [1215, 1365])
            self.assertEqual(r["sets"][3]["counts"]["control"], [1155, 1215])
            self.assertEqual(r["sets"][2]["counts"]["control"], [1275, 1275])

    def test_incomplete_film_or_pairs_rejected(self):
        with self.assertRaises(ValueError):
            crossfilm.check_cache([{}] * 4, self.rows)
        self.logs[2].pop("5")
        with self.assertRaises(ValueError):
            crossfilm.payload(self.rows, self.logs, "coverage")
