from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phl_brains import evidence as ev
from phl_brains.ctu.report import summarize

RUN = Path(__file__).resolve().parents[1] / "progress" / "runs" / "s5-dev.json"


def call(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = ev.main([str(a) for a in args])
    return code, out.getvalue(), err.getvalue()


def bench(changes, clean=()):
    """changes: game -> list of gap changes. clean: case index -> (before, after)."""
    clean = dict(clean)
    cases = []
    for game, values in changes.items():
        for i, x in enumerate(values):
            a, b = clean.get(len(cases), (True, True))
            cases.append(dict(id=f"{game}-{i:02d}", reference=dict(gap_m=0.5, clean=a),
                              candidate=dict(gap_m=0.5 + x, clean=b)))
    every = [x for v in changes.values() for x in v]
    pairs = [(c["reference"]["clean"], c["candidate"]["clean"]) for c in cases]
    return dict(benchmark="pickup-v1", split="dev", name="Demo", brain_sha256="b", reference_sha256="r",
                cases=cases, overall=dict(gained=pairs.count((False, True)), lost=pairs.count((True, False)),
                                          delta_m=round(sum(every) / len(every), 6)))


def trial(doc, goals=None, brain="f" * 64):
    """A made-up trial with chosen shift results. It is only for testing the arithmetic."""
    doc = copy.deepcopy(doc)
    old = doc["spec"]["brains"][0]
    doc["spec"]["brains"][0] = brain
    for j, leg in enumerate(doc["legs"]):
        for player in leg["players"]:
            if player["brain"] == old:
                player["brain"] = brain
        if goals and j in goals:
            leg["goal"] = goals[j]
    doc["summary"] = summarize(doc["spec"], doc["legs"])
    return doc


class Tests(unittest.TestCase):
    def test_noise_comes_from_the_published_study(self):
        study = json.loads((RUN.parents[2] / "research" / "sample_size" / "results.json").read_text())
        self.assertEqual(study["goals_per_minute"], ev.GOALS_PER_MINUTE)
        self.assertEqual(study["measures"].keys(), ev.HUMAN.keys())
        for name, row in study["measures"].items():
            for saved, used in zip((row["team_mean"], row["window_variance"], row["game_variance_per_window"]),
                                   ev.HUMAN[name], strict=True):
                self.assertAlmostEqual(saved / used, 1, 3, name)
        for saved, used in zip(study["loose_time"], ev.UNRESOLVED, strict=True):
            self.assertAlmostEqual(saved / used, 1, 3)

    def test_exact_tests_match_hand_counts(self):
        self.assertEqual(ev.sign_test(0, 0), 1)
        self.assertEqual(ev.sign_test(6, 0), 2 / 64)
        self.assertEqual(ev.sign_test(1, 9), ev.sign_test(9, 1))
        self.assertAlmostEqual(ev.sign_test(1, 9), 22 / 1024)
        self.assertEqual(ev.sign_flip([]), 1)
        self.assertEqual(ev.sign_flip([0, 0]), 1)
        self.assertEqual(ev.sign_flip([1] * 6 + [0] * 9), 2 / 64)
        # Totals of 3, 1, -1 and -3 are equally likely after flipping 1 and 2.
        self.assertEqual(ev.sign_flip([2, -1]), 1)
        self.assertEqual(ev.sign_flip([2, 1]), 0.5)
        with self.assertRaises(ValueError):
            ev.sign_flip([0.5])

    def test_interval_uses_games(self):
        for x in ev.cluster_interval([[0.1] * 5, [0.1] * 5]):
            self.assertAlmostEqual(x, 0.1)
        # Game means -0.1 and 0.1 have a standard error of 0.1 and one degree of freedom.
        # More races inside the two games must not make this narrower.
        for size in (1, 50):
            low, high = ev.cluster_interval([[-0.1] * size, [0.1] * size])
            self.assertAlmostEqual(low, -1.2706)
            self.assertAlmostEqual(high, 1.2706)
        low, high = ev.cluster_interval([[1.0], [2.0], [3.0]])
        self.assertAlmostEqual(high - 2, 4.303 / 3**0.5)
        self.assertAlmostEqual(low + high, 4)
        self.assertIsNone(ev.cluster_interval([[0.1, 0.2]]))
        self.assertEqual(len(ev.T95), 30)
        with self.assertRaises(ValueError):
            ev.cluster_interval([])

    def test_interval_covers_the_truth(self):
        """Games differ as much as race noise does. Two games must still cover about 95%."""
        rng = random.Random(4)
        for games in (2, 3, 10):
            hits = 0
            for _ in range(1500):
                groups = []
                for _ in range(games):
                    shift = rng.gauss(0, 1)
                    groups.append([shift + rng.gauss(0, 2) for _ in range(4)])
                low, high = ev.cluster_interval(groups)
                hits += low <= 0 <= high
            self.assertTrue(0.93 < hits / 1500 < 0.97, (games, hits / 1500))


class Report(unittest.TestCase):
    def test_change_warning_and_clean_counts(self):
        doc = bench({"A": [-0.1, -0.2], "B": [-0.3, 0.0]}, {0: (False, True), 1: (True, False), 2: (False, True)})
        got = ev.analyze_bench(doc)
        self.assertAlmostEqual(got["delta"], -0.15)
        self.assertEqual((got["gained"], got["lost"], got["clean_p"]), (2, 1, 1))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "dev.json"
            path.write_text(json.dumps(doc))
            code, out, _ = call("report", path)
            self.assertEqual((code, out), call("report", path)[:2])
        self.assertEqual(code, 0)
        self.assertIn("WARNING: few games (2)", out)
        self.assertIn("cannot reach 0.05", out)

    def test_two_games_or_one_do_not_prove_a_change(self):
        """Ninety consistent races and many clean losses still come from two games."""
        doc = bench({"A": [0.1] * 45, "B": [0.2] * 45}, {i: (True, False) for i in range(20)})
        got = ev.analyze_bench(doc)
        self.assertLess(got["interval"][0], 0)
        self.assertGreater(got["interval"][1], 0)
        self.assertEqual(got["clean_p"], 1)  # Every loss is in one game.
        self.assertLess(got["clean_race_p"], 0.001)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "dev.json"
            path.write_text(json.dumps(bench({"A": [0.1, 0.2]})))
            code, out, _ = call("report", path)
        self.assertEqual(code, 0)
        self.assertIn("one game cannot show", out)


    def test_enough_games_clear_result(self):
        doc = bench({f"G{i}": [-0.1, -0.12, -0.08] for i in range(10)})
        self.assertAlmostEqual(ev.analyze_bench(doc)["games_p"], 2 / 1024)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "dev.json"
            path.write_text(json.dumps(doc))
            _, out, _ = call("report", path)
        self.assertNotIn("WARNING", out)
        self.assertIn("the gap is smaller", out)

    def test_bad_reports(self):
        doc = bench({"A": [0.1, 0.2]})
        doc["overall"]["delta_m"] = -1
        with self.assertRaisesRegex(ValueError, "do not agree"):
            ev.analyze_bench(doc)
        for bad in ({}, [], dict(benchmark="pickup-v1"), None):
            with self.assertRaises(ValueError):
                ev.analyze_bench(bad)
        doc = bench({"A": [0.1, 0.2]})
        doc["cases"][1]["id"] = doc["cases"][0]["id"]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            ev.analyze_bench(doc)
        code, _, err = call("report", "missing.json")
        self.assertEqual(code, 1)
        self.assertIn("missing.json", err)


class Power(unittest.TestCase):
    def test_sample_sizes(self):
        chance = ev.goal_chance()
        self.assertAlmostEqual(chance, 0.1321, places=4)
        needs = [ev.shifts_needed(g, chance) for g in (0.01, 0.02, 0.05, 0.1)]
        self.assertEqual(needs, sorted(needs, reverse=True))
        self.assertTrue(all(n % 2 == 0 for n in needs))
        # Textbook normal formula: (1.95996 + 0.84162)^2 * (2p - d^2) / d^2.
        self.assertAlmostEqual(needs[1], 7.8489 * (2 * chance - 0.0004) / 0.0004, delta=3)
        self.assertLess(ev.shifts_needed(0.02, chance, overlap=0.5), needs[1])
        self.assertIsNone(ev.smallest_gain(12, chance))
        gain = ev.smallest_gain(1000, chance)
        self.assertLessEqual(ev.shifts_needed(gain, chance), 1000)
        self.assertGreater(ev.shifts_needed(gain * 0.99, chance), 1000)

    def test_command(self):
        code, out, _ = call("power")
        self.assertEqual(code, 0)
        self.assertIn("Taking every goal would not be enough", out)
        self.assertIn("Retained handles", out)
        code, out, _ = call("power", "--gain", 5, "--shifts", 480, "--seconds", 20)
        self.assertEqual(code, 0)
        self.assertNotIn("Retained handles", out)
        for bad in (["--gain", 90], ["--gain", 0], ["--gain", "nan"], ["--shifts", 11], ["--overlap", 1],
                    ["--power", 2], ["--alpha", 0], ["--tilt", 0.5], ["--goals-per-minute", "nan"]):
            code, _, err = call("power", *bad)
            self.assertEqual(code, 1, bad)
            self.assertTrue(err.strip())


class Series(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = json.loads(RUN.read_bytes())

    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def save(self, name, doc):
        path = Path(self.folder.name) / name
        path.write_text(json.dumps(doc))
        return path

    def test_paired_goal_change(self):
        # Candidate is red in even legs and blue in odd legs.
        doc = trial(self.base, {0: 1, 2: 1, 4: 1, 7: -1, 9: -1})
        result = ev.analyze_series([RUN, self.save("t.json", doc)])
        self.assertEqual([r["changes"]["goals"] for r in result["rows"]], [1, 1, 1, 1, 1, 0])
        goals = result["tests"]["goals"]
        self.assertEqual((goals["total"], goals["better"], goals["worse"], goals["p"]), (5, 5, 0, 2 / 32))
        self.assertTrue(ev.level(result, "goals").startswith("promising. Development"))
        self.assertEqual(result["tests"]["kept"]["total"], 0)
        self.assertEqual(ev.level(result, "kept"), "no change")

    def test_same_brain_is_a_control(self):
        code, out, _ = call("series", RUN, RUN)
        self.assertEqual(code, 0)
        self.assertIn("control run", out)
        self.assertIn("At least 6 must change", out)
        self.assertEqual(ev.leading(self.base)[0]["passes"],
                         sum(e["kind"] == "pass" and (e["actor"] < 5) == (j == 0) for j in (0, 1)
                             for e in self.base["legs"][j]["tracking"]["events"]) * 2
                         - sum(e["kind"] == "pass" for j in (0, 1)
                               for e in self.base["legs"][j]["tracking"]["events"]))

    def test_refuses_mismatched_setups(self):
        for key in ("runner", "game", "weights", "environment"):
            doc = trial(self.base)
            doc["spec"][key] = "changed" if key != "environment" else {}
            if key == "game":
                doc["spec"][key] = "B1572"
                doc["summary"] = summarize(doc["spec"], doc["legs"])
            code, _, err = call("series", RUN, self.save(f"{key}.json", doc))
            self.assertEqual(code, 1)
            self.assertIn(f"different {key}", err)
        doc = trial(self.base)
        doc["summary"]["goals"] = [9, 0]
        code, _, err = call("series", RUN, self.save("edited.json", doc))
        self.assertEqual(code, 1)
        self.assertIn("do not agree", err)

    def test_pooling_rules_and_bad_files(self):
        path = self.save("t.json", trial(self.base, {0: 1}))
        other = self.save("u.json", trial(self.base, brain="e" * 64))
        for args, message in (([RUN], "baseline followed"), ([RUN, path, RUN, path], "twice"),
                              ([RUN, path, RUN, other], "different trial brain"),
                              ([RUN, self.save("x.json", {})], "Expected two result.json"),
                              ([RUN.with_suffix(".json.gz"), path], "not a JSON file"),
                              ([RUN, "missing.json"], "missing.json")):
            code, _, err = call("series", *args)
            self.assertEqual(code, 1, message)
            self.assertIn(message, err)

    def test_labels_follow_the_ladder(self):
        good = dict(total=9, p=0.04, helps=True, better=9, worse=0, spread=3)

        def label(n, p, loss=1.0, start="T01"):
            tests = dict(goals=dict(good, p=p), kept=dict(good, helps=False, p=loss))
            rows = [dict(start=start)] * n
            return ev.level(dict(rows=rows, tests=tests, mode="5v5", frames=900, same=False), "goals")
        self.assertEqual(label(6, 0.04), "promising")
        self.assertEqual(label(18, 0.04), "supported")
        self.assertEqual(label(18, 0.3), "not shown")
        self.assertIn("independent", label(120, 0.005))
        self.assertIn("promising. Development", label(24, 0.04, start="D01"))
        self.assertIn("promising. Development", label(120, 0.005, start="D01"))
        self.assertIn("mixed", label(18, 0.04, loss=0.01))


if __name__ == "__main__":
    unittest.main()
