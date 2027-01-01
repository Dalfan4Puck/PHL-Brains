import copy
import unittest
from research.duel import crossover


def fixture():
    rows = []
    for i, (carrier, checker) in enumerate([("A", "A"), ("A", "B"), ("C", "A"), ("C", "B")]):
        table = {}
        for j in range(6):
            meta = dict(
                opening=f"1v1-G0{71 + j // 2}-2420",
                players=[carrier, checker],
                kind="trailing",
                carrier=0,
                seconds=9,
                index=j,
                seed=88 + j,
            )
            d = dict.fromkeys(crossover.FIELDS, 0)
            d["control"] = [200, 225, 190, 200][i] + j
            d["attackingTime"] = 210 + j
            c = {**d, "attackingTime": d["control"], "control": d["attackingTime"]}
            events = {s: {"hits": [], "control": []} for s in ("carrier", "defender")}
            table[str(j)] = dict(
                meta=meta, initial=f"key{j}", defender=d, carrier=c, events=events, ticks=900
            )
        rows.append(table)
    return rows


class Crossover(unittest.TestCase):
    def test_partition_late_checks_without_double_credit(self):
        row = fixture()[0]["0"]
        row["defender"].update(urgent=1, lastResort=1)
        clear = dict(tick=52, beaten=True, safe=True, held=False, separated=True)
        hit = row["events"]["defender"]["hits"]
        hit.extend([{**clear, "tick": 21, "held": True}, clear])
        other = row["events"]["carrier"]["control"]
        other.append([120, 125])

        def result():
            return list(crossover.late(row, "defender").values())

        self.assertEqual(result(), [1, 0, 0, 0, 0, 0])
        other[0] = [121, 126]
        self.assertEqual(result(), [1, 0, 0, 1, 0, 0])
        other.clear()
        hit.pop(0)
        self.assertEqual(result(), [0, 1, 0, 0, 1, 0])
        row["ticks"] = 151
        self.assertEqual(result(), [0, 1, 0, 0, 0, 1])
        hit[0]["separated"] = False
        with self.assertRaises(ValueError):
            result()
        row["defender"]["urgent"] = 0
        self.assertEqual(result(), [0, 0, 1, 0, 0, 1])

    def test_interaction_shares_game_draws(self):
        report = crossover.paired(fixture())
        self.assertEqual(report["games"], 3)
        self.assertEqual(report["defender"]["interaction"]["margin"]["total"], -90)
        self.assertEqual(report["defender"]["interaction"]["margin"]["high"], -15)
        self.assertEqual(report["defender"]["defendEvade"]["control"]["mean"], 10)
        self.assertEqual(report["carrier"]["interaction"]["margin"]["low"], 15)
        self.assertEqual(report["carrier"]["carryNew"]["margin"]["mean"], 25)

    def test_require_orthogonal_pairing(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, "four"):
            crossover.validate(rows[:3])
        with self.assertRaisesRegex(ValueError, "one player"):
            crossover.validate([*rows[:3], copy.deepcopy(rows[2])])
        rows[3]["0"]["meta"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "seed"):
            crossover.validate(rows)

    def test_remove_early_rows_from_every_arm(self):
        subset = crossover.filtered(fixture(), ["1", "3"])
        info = crossover.paired(subset)
        self.assertEqual(info["games"], 2)
        self.assertEqual(info["defender"]["interaction"]["margin"]["total"], -30)
