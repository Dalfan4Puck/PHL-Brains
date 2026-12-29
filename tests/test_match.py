"""Portable CTU checks. No Unity install, network, weights, or credentials required."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from phl_brains import FIELDS
from phl_brains.ctu import cli, compare, drills, hockey, report, series, viewer

try:
    import numpy as np
except ImportError:
    np = None


def fixture(mode="5v5"):
    solo = mode.startswith("1v0")
    roles = [1] + [0] * 8 + [3 if mode == "1v0-g" else 0] if solo else [1, 1, 2, 2, 3] * 2
    spec = dict(
        format=series.FORMAT,
        starts=[["D01", "pose"]],
        brains=["a", "b"],
        frames=90,
        mode=mode,
        solo=solo,
        roles=[roles],
        game="B1692",
        ctu="trial",
        tuner="s5",
        engine={},
        weights="W",
        layout="L",
        runner="R",
        environment={},
        sdk="test",
        openings="O",
        human="H",
    )
    legs = []
    for j in (0, 1):
        players = [
            dict(brain=d, changed=0, fired=0) for d in spec["brains"][:: 1 - 2 * j][: 1 if solo else 2]
        ]
        metrics = [dict.fromkeys(report.COUNTS, 0) for _ in range(10)]
        metrics[0]["controlTicks"] = 120 - j * 50
        ticks = [dict.fromkeys(hockey.FIELDS, 0) for _ in range(10)]
        ticks[0].update(possession=30 - j * 10, carries=1, eligible=1, sustained=1 - j)
        tracking = dict(
            version=hockey.VERSION, skaters=ticks, frames=90, loose=60 + j * 10, unresolved=60 + j * 10
        )
        legs.append(
            dict(
                roles=roles,
                start="D01",
                kind="recover",
                pose="pose",
                initial="state",
                frames=90,
                goal=1 if j == 0 else 0,
                players=players,
                metrics=metrics,
                physics=dict(ticks=300, hooks=19, scale=1.05, massPairs=1),
                events=[],
                tracking=tracking,
            )
        )
    return spec, legs


class Pairing(unittest.TestCase):
    def test_actual_house_has_no_overrides(self):
        self.assertEqual(cli.entry("house").digest, cli.entry("outlet").digest)
        self.assertFalse(cli.entry("house").rules)

    def test_swap_belongs_to_brain_and_uncontrolled_time_is_shared(self):
        spec, legs = fixture()
        result = report.summarize(spec, legs)
        self.assertEqual(result["goals"], [1, 0])
        self.assertEqual([f["controlTicks"] for f in result["forwards"]], [120, 70])
        self.assertEqual([t["controlShare"] for t in result["teams"]], [0.631579, 0.368421])
        self.assertEqual([x["counts"]["loose"] for x in result["common"]], [130, 130])
        self.assertEqual([x["counts"]["possession"] for x in result["common"]], [30, 20])
        self.assertEqual(result["human"]["games"], 62)
        self.assertIn("PHL median", report.text(result, spec))
        legs[1]["goal"] = -1
        self.assertEqual(report.summarize(spec, legs)["goals"], [2, 0])

    def test_solo_has_two_independent_denominators_and_no_human_target(self):
        for mode in ("1v0", "1v0-g"):
            spec, legs = fixture(mode)
            result = report.summarize(spec, legs)
            self.assertEqual([x["counts"]["loose"] for x in result["common"]], [60, 70])
            self.assertEqual(result["teams"][0]["controlShare"], 0.4)
            self.assertEqual(result["goals"], [1, 0])
            self.assertIsNone(result["human"])
            self.assertNotIn("PHL median", report.text(result, spec))
            self.assertNotIn("blue.jsonl.gz", series.outputs(dict(spec, traces=True, tapes=True)))

    def test_fail_closed(self):
        for key, val in (
            ("initial", "other"),
            ("goal", 2),
            ("players", []),
            ("roles", [1] * 10),
            ("frames", 0),
            ("pose", "other"),
        ):
            spec, legs = fixture()
            legs[1][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.summarize(spec, legs)
        spec, legs = fixture()
        with self.assertRaises(ValueError):
            report.summarize(spec, legs[:1])
        legs[1]["tracking"]["loose"] = 71
        with self.assertRaises(ValueError):
            report.summarize(spec, legs)
        spec, legs = fixture()
        legs[0]["metrics"][0]["targets"] = 2
        with self.assertRaises(ValueError):
            report.summarize(spec, legs)

    def test_paired_compare_requires_same_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = (Path(directory) / s for s in ("a.json", "b.json"))
            spec, legs = fixture()
            doc = dict(spec=spec, legs=legs, summary=report.summarize(spec, legs))
            a.write_text(json.dumps(doc), encoding="utf8")
            self.assertIn("Identical entry", compare.compare(a, a))
            # Every setting must match. Patch read so that only the pairing check can object.
            for key in sorted(spec.keys() - {"format", "brains"}):
                other = dict(doc, spec=dict(spec, **{key: "different"}))
                with self.subTest(key=key), patch.object(compare, "read", side_effect=(doc, other)):
                    with self.assertRaisesRegex(ValueError, f"different {key}"):
                        compare.compare(a, b)
            spec["brains"][1] = "different"
            legs[0]["players"][1]["brain"] = legs[1]["players"][0]["brain"] = "different"
            b.write_text(json.dumps(doc), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "opposing"):
                compare.compare(a, b)

    def test_compare_shows_the_change_and_rechecks_each_run(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = (Path(directory) / s for s in ("a.json", "b.json"))
            spec, legs = fixture()

            def save(path, **changes):
                doc = dict(spec=spec, legs=legs, summary=report.summarize(spec, legs))
                path.write_text(json.dumps(dict(doc, **changes)), encoding="utf8")

            legs[1]["goal"] = 1
            save(a)
            # A new entry no longer scores on red, and holds the puck for longer on blue.
            spec["brains"][0] = legs[0]["players"][0]["brain"] = legs[1]["players"][1]["brain"] = "new"
            legs[0]["goal"] = 0
            legs[1]["metrics"][5]["controlTicks"] = 50
            save(b)
            text = compare.compare(a, b)
            for line in (
                "| Goal difference | +0 | -1 |",
                "| Forward control | 1.20 s | 1.70 s |",
                "| Time in control (30 Hz) | 16.7% | 16.7% |",
                "| D01 recover | -1 | +0.50 s |",
                "Short diagnostic comparison.",
            ):
                self.assertIn(line, text)
            self.assertNotIn("Identical entry", text)
            self.assertIn("| D01 recover | +1 | -0.50 s |", compare.compare(b, a))
            legs[0]["initial"] = legs[1]["initial"] = "moved"
            save(b)
            with self.assertRaisesRegex(ValueError, "starting positions"):
                compare.compare(a, b)
            for change, message in (
                (dict(summary=dict(report.summarize(spec, legs), goalDifference=9)), "do not agree"),
                (dict(spec=dict(spec, format="other")), "CTU series"),
                (dict(spec=dict(spec, starts=spec["starts"] * 25)), "CTU series"),
            ):
                save(b, **change)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    compare.compare(a, b)

    def test_replay_is_offline_and_escapes_embedded_data(self):
        spec, legs = fixture()
        spec["x"] = "</script><script>alert(0)</script>"
        doc = dict(spec=spec, legs=legs, summary=report.summarize(spec, legs))
        movies = [[[0] * 43] * 91] * 2
        page = viewer.render(doc, movies)
        self.assertNotIn(b"</script><script>alert", page)
        self.assertNotIn(b"__MATCH_DATA__", page)
        self.assertNotIn(b"<script src", page)
        self.assertEqual(page, viewer.render(json.loads(json.dumps(doc, sort_keys=True)), movies))
        with self.assertRaises(ValueError):
            viewer.render(doc, movies[:1])


@unittest.skipUnless(np is not None, "Optional NumPy checks for the CTU runner")
class Lineups(unittest.TestCase):
    def test_all_starts_and_empty_slots(self):
        from phl_brains.ctu import openings, skater
        from phl_brains.ctu.protocol import validate

        self.assertEqual(len(drills.MODES), 34)
        for mode in drills.MODES:
            in_play = 1 if mode.startswith("1v0") else 2
            deck = openings.schedule(openings.ALL, mode)
            self.assertEqual(len({p.digest() for p in deck}), 24)
            for p in deck:
                self.assertEqual(p.name, mode)
                validate(p.b[-1])
                self.assertTrue(p.roles[p.focus])
                self.assertEqual(p.roles[0], 1)
                self.assertEqual(p.roles[5], in_play - 1)
                self.assertFalse(p.b[:, p.roles == 0].any())
            x = deck[1]
            for slot in (0, 5)[:in_play]:
                view = skater.view(x.b[-1], x.b[-4], x.f[-1, 4:10], x.roles, slot, np.zeros(12), 0, 200)
                self.assertEqual(set(view), set(FIELDS))
                self.assertTrue(all(np.isfinite(v) for v in view.values()))
                if in_play == 1:
                    for key in ("threat", "pressure", "mate_gap", "our_goalie.distance", "rival1.distance"):
                        self.assertEqual(view[key], 120.0)
                    self.assertEqual(view["goalie.distance"] == 120, mode == "1v0")

    def test_compare_checks_every_setting_of_a_series(self):
        """The compare test loops over the fixture, so it needs every setting of a real series."""
        from phl_brains.ctu import openings

        deck, brains = openings.schedule(["D03"]), [cli.entry("house")] * 2
        with patch.dict(sys.modules, torch=SimpleNamespace(__version__="0")):
            spec = series.specification(dict(game="B1692", ctu="trial"), deck, brains, 90, True, True)
        self.assertEqual(spec.keys(), fixture()[0].keys() | {"traces", "tapes"})

    def test_invalid_schedules(self):
        from phl_brains.ctu import openings

        for ids, mode in ((["D01", "D01"], "5v5"), (["S01"], "5v5"), (["D01"], "9v9"), ([], "5v5")):
            with self.assertRaises(ValueError):
                openings.schedule(ids, mode)

    def test_drill_translation_and_pair_controls(self):
        from phl_brains.ctu import openings, skater
        from phl_brains.ctu.geometry import blade, length
        from phl_brains.ctu.protocol import timing

        for mode in ("1v0", "1v0-g"):
            skills = openings.schedule(tuple(openings.SOLO), mode)
            for p in skills:
                q = openings.schedule([openings.SOLO[p.id][0]], mode)[0]

                def gap(play):
                    return length(blade(play.b[:, 0])[0] - play.f[:, 4:7])

                np.testing.assert_allclose(gap(p), gap(q), atol=0.00002)
                np.testing.assert_array_equal(p.b[:, 9], q.b[:, 9])
                pair = skater.Pair(p, [cli.entry("house")], 30)
                frame = SimpleNamespace(b=p.b[-1], f=p.f[-1])
                cmd = np.zeros((10, 12), "f")
                wrist = {0: np.full((3, 3), 2.0, "f")}
                move, adjusted = pair.apply(frame, cmd, wrist, 0)
                np.testing.assert_array_equal(move, cmd)
                np.testing.assert_array_equal(adjusted[0], wrist[0])
                with self.assertRaises(ValueError):
                    pair.apply(frame, cmd, wrist, 0)
        self.assertEqual(sum(timing(t) for t in range(900)), 3000)

    def test_post_and_in_tracks_long_flight(self):
        from phl_brains.ctu.finish import destination

        n = 355
        p = np.zeros((n, 6), "f")
        p[:, 0] = 1.52
        p[:, 1] = 0.08
        p[:, 2] = np.linspace(-19, 41, n)
        p[:, 5] = 17.0
        touches = np.zeros((n, 10), bool)
        iron = np.zeros(n, bool)
        iron[347] = True
        goal = np.zeros(n, int)
        goal[350] = 1
        item = destination(p, touches, iron, goal, 1, 2)
        self.assertEqual(item["end"], 350)
        self.assertEqual(item["result"], "goal")
        self.assertTrue(item["placed"])
        self.assertTrue(item["onTarget"])
        touches[348, 9] = True
        self.assertFalse(destination(p, touches, iron, goal, 1, 2)["onTarget"])
