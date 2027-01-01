"""A check and a subsequent controlled breakout must be on the correct skater's clock."""

import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import longshift, shiftfilm, recount, shiftstats


class Configuration(unittest.TestCase):
    def test_seats(self):
        a, b = recount.SHOOTING, recount.BOTH_ENDS
        self.assertEqual(
            recount.LONG_SHIFT, {"longA": [a, a], "longB": [a, b], "longC": [b, a], "longD": [b, b]}
        )
        self.assertEqual(longshift.SECONDS, 24)

    def test_clearance(self):
        history = {61: [4200, 6000]}
        self.assertFalse(longshift.allowed(history, 61, 6719))
        self.assertFalse(longshift.allowed(history, 61, 4150))
        self.assertTrue(longshift.allowed(history, 61, 6720))
        self.assertTrue(longshift.allowed(history, 61, 3480))
        self.assertTrue(longshift.allowed(history, 61, 5000))

    @staticmethod
    def packs():
        turn = dict(base=recount.SWITCH, carry="H", check="I")
        own = {"body": np.zeros(2), "hands": np.ones(2)}
        balance = dict(copy=1, steering=turn, balance="risk")
        inside = dict(copy=1, steering=dict(base=recount.SWITCH, check="I", inside=True))
        release = dict(copy=1, release=dict(parent=recount.SWITCH))
        return [(dict(own, feet=np.zeros(2)), balance), (own, inside), ({"body": np.zeros(2)}, release)]

    def test_both_ends(self):
        p = self.packs()
        q = longshift.combine(p)
        self.assertEqual(q["combination"], longshift.METHOD)
        self.assertTrue(q["steering"]["inside"])
        self.assertEqual(q["release"], p[2][1]["release"])
        self.assertNotIn("inside", p[0][1]["steering"])

    def test_disjoint_or_wrong_parent(self):
        for key in ("weights", "source", "steering", "release"):
            with self.subTest(key=key):
                p = self.packs()
                if key == "weights":
                    p[2][0]["body"][1] = 1
                if key == "source":
                    p[1][1]["copy"] = 2
                if key == "steering":
                    p[1][1]["steering"]["check"] = "J"
                if key == "release":
                    p[2][1]["release"]["parent"] = "x"
                with self.assertRaises(ValueError):
                    longshift.combine(p)

    def test_wrong_fixtures(self):
        with patch.object(longshift, "board", return_value="other"):
            with self.assertRaises(ValueError):
                shiftfilm.fixture(None, "longD")


class Markers(unittest.TestCase):
    def setUp(self):
        self.entry = dict(
            meta={"carrier": 5},
            ticks=280,
            events={
                "carrier": {"control": [[0, 50], [120, 169]]},
                "defender": {"control": [[60, 114], [172, 237]]},
            },
        )
        self.film = dict(
            rows={0: dict(spans=[], hits={58: 2}), 1: dict(spans=[[25, 49]], hits={})},
            shots=[dict(actor=0, tick=236, speed=25.8, result="wide", depth=17.1)],
            goal=0,
        )
        self.hit = dict(
            us=0,
            tick=58,
            start=60,
            end=114,
            held=True,
            clear=False,
            beaten=True,
            breakout=True,
            breakoutAt=96,
        )

    def test_recovery_is_not_counted_twice(self):
        events = shiftfilm.story(self.entry, self.film, [self.hit])
        self.assertEqual([x["t"] for x in events], [0, 25, 58, 96, 236])
        self.assertEqual([x["s"] for x in events], [1, 1, 0, 0, 0])
        self.assertEqual(events[2]["detail"], "Backhand · 0.54 s hold")
        self.assertEqual(events[2]["name"], "Recovery from behind")
        self.assertEqual(events[2]["tags"], ["check", "behind", "recovery", "back"])
        self.assertEqual(events[3]["tags"], ["exit"])
        self.assertEqual(events[-1]["tags"], ["shot"])
        self.assertIn("25.8", events[-1]["detail"])

    def test_clear_separate_from_goal_and_control(self):
        self.film["goal"] = -1
        self.entry["events"]["defender"]["control"] = []
        h = dict(self.hit, held=False, clear=True, breakout=False, start=None)
        events = shiftfilm.story(self.entry, self.film, [h])
        self.assertEqual(events[-2]["name"], "Shot · Wide")
        self.assertEqual(events[2]["name"], "Clear from behind")
        self.assertEqual((events[-1]["name"], events[-1]["s"], events[-1]["t"]), ("Goal", 1, 279))

    def test_return_is_not_a_clear(self):
        self.entry["events"]["defender"]["control"] = []
        h = dict(self.hit, held=False, clear=False, returned=True, breakout=False, start=None)
        events = shiftfilm.story(self.entry, self.film, [h])
        self.assertEqual(events[2]["tags"], ["check", "behind", "return"])

    def test_bad_event_clock(self):
        self.film["shots"][0]["tick"] = 280
        with self.assertRaises(ValueError):
            shiftfilm.story(self.entry, self.film, [])


class Calculations(unittest.TestCase):
    def test_zero_clock(self):
        v = shiftstats.breakdown(np.full(50, -1), 0, [], [])
        self.assertEqual(set(v.values()), {0})

    def test_takeaway_rush(self):
        q = np.r_[
            np.full(7, -1), np.zeros(20), np.full(35, 5), np.zeros(73), np.full(20, -1), np.zeros(15)
        ]
        h = dict(
            held=True,
            start=62,
            end=135,
            sustained=False,
            breakout=True,
            clear=False,
            beaten=True,
            short=False,
        )
        g = dict(held=False, start=None, clear=True, beaten=True, short=False)
        events = [dict(tick=i, result="goal") for i in (20, 140, 151)]
        v = shiftstats.breakdown(q, 0, [h, g], events)
        self.assertEqual((v["first"], v["laterTicks"], v["laterLong"]), (20, 88, 1))
        self.assertEqual((v["clearOnly"], v["emergencyWin"], v["skatingOut"]), (1, 1, 1))
        self.assertEqual((v["shotAfterCheck"], v["goalsAfterCheck"]), (1, 1))
        q[139] = 5
        self.assertFalse(shiftstats.breakdown(q, 0, [h], events)["shotAfterCheck"])

    def test_roles(self):
        def leg(tag, car, defend):
            meta = dict(
                opening="1v1-G061-190",
                kind="facing",
                carrier=0,
                seconds=24,
                index=0,
                seed=0,
                players=recount.LONG_SHIFT[tag],
            )

            def role(x, y):
                r = dict.fromkeys([*shiftstats.lineplay.METRICS, *shiftstats.EXTRA], 0)
                return dict(r, control=x, attackingTime=y, first=x, speedSum=x * 4500)

            return {
                "k": dict(
                    meta=meta,
                    initial=1,
                    ticks=2400,
                    carrier=role(car, defend),
                    defender=role(defend, car),
                )
            }

        raw = {
            k: leg(k, *v)
            for k, v in zip(
                ("longA", "longB", "longC", "longD"),
                [(600, 400), (700, 600), (800, 520), (600, 600)],
                strict=True,
            )
        }
        r = shiftstats.finish_report(raw, ["k"])
        q = r["againstShooter"]
        self.assertEqual(q["after"]["meanCarrySpeed"], 4.5)
        self.assertTrue(q["passed"])
        self.assertEqual((q["games"], q["shifts"]), (1, 2))
        self.assertEqual(q["delta"]["margin"]["total"], 180)
        self.assertEqual(q["delta"]["margin"]["low"], 90)
        self.assertEqual(r["twincheck"]["delta"]["margin"]["total"], 280)
        self.assertEqual(r["twincarry"]["delta"]["margin"]["total"], -100)
        raw["longB"]["k"]["defender"]["targetMargin"] = -1
        self.assertFalse(shiftstats.finish_report(raw, ["k"])["againstShooter"]["passed"])
