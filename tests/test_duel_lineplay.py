import copy
import unittest
from research.duel import lineplay as line


def matches():
    d = {}
    for n in range(4):
        d[str(n)] = dict(
            initial="o" + str(n),
            meta=dict(
                opening=f"1v1-G0{61 + n // 2}-22",
                players=["C", "D"],
                kind="close",
                carrier=n % 2 * 5,
                seconds=9,
                index=n,
                seed=n,
            ),
            ticks=840,
            carrier=dict.fromkeys(line.METRICS, 0),
            defender=dict.fromkeys(line.METRICS, 0),
        )
        for side in ("carrier", "defender"):
            d[str(n)][side].update(control=210, attackingTime=210)
    return d


class TwoRoles(unittest.TestCase):
    def test_same_game_held_together(self):
        a = matches()
        b, c = copy.deepcopy(a), copy.deepcopy(a)
        for n, k in enumerate(sorted(a)):
            b[k]["meta"]["players"][0] = "E"
            c[k]["meta"]["players"][1] = "E"
            # A very good shift with possession always coincides with a loss
            # in the opposite role. Sampling roles independently misses this.
            b[k]["carrier"]["control"] += 100 if n < 2 else -50
            c[k]["defender"]["control"] += -90 if n < 2 else 60
        legs = [(a, b, "carrier"), (a, c, "defender")]
        report = line.compare_roles(legs)
        self.assertTrue(report["passed"])
        self.assertEqual(report["shifts"], 8)
        self.assertEqual(report["games"], 2)
        self.assertEqual(report["before"]["percent"]["loose"], 50)
        self.assertEqual(report["delta"]["margin"], dict(total=40, mean=5.0, low=5.0, high=5.0))
        b["1"]["carrier"]["ga"] = 1
        self.assertFalse(line.compare_roles(legs)["passed"])

    def test_same_opponent(self):
        d = matches()
        b = copy.deepcopy(d)
        for key in b:
            b[key]["meta"]["players"][1] = "other"
        with self.assertRaisesRegex(ValueError, "one skater"):
            line.compare_roles([(d, b, "carrier")])
        b["0"]["carrier"]["control"] = 900
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            line.values(b["0"], "carrier")

    def test_same_opponent_on_both_seats(self):
        self.assertEqual(line.matchups()[1]["main"], ["lead", "trail"])
        trials, groups = line.matchups(True)
        self.assertEqual(sorted(sum(groups.values(), [])), sorted(trials))
        for pair in groups.values():
            self.assertEqual([trials[t][1:] for t in pair], [("AL", "carrier"), ("AK", "defender")])
        self.assertEqual([trials[t][0] for t in groups["main"]], ["V", "W"])

    def test_decision_before_or_after_hit(self):
        d = dict(events=dict(carrier=dict(control=[[2, 5]]), defender=dict(control=[[5, 12]])))
        values = [line.previous_owner(d, "defender", i) for i in (0, 2, 5, 6, 12, 13)]
        self.assertEqual(values, ["unknown", "loose", "other", "own", "own", "loose"])
