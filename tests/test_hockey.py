"""Hockey measures must mean the same thing in a replay and in a simulated shift."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from phl_brains.challenge.archive import Block, catalog
from phl_brains.ctu import assets, hockey, install, reference

try:
    import numpy as np
except ImportError:
    np = None


class TrainingGames(unittest.TestCase):
    def test_coverage(self):
        data = reference.saved()
        games = {g["id"]: g for p in catalog()["packs"][:12] for g in p["games"]}
        self.assertEqual(list(games), [g["id"] for g in data["games"]])
        for g in data["games"]:
            a, b = g["teams"]
            self.assertEqual(a["frames"], games[g["id"]]["five_on_five"])
            self.assertEqual(a["frames"], b["frames"])
            self.assertEqual(a["frames"], a["possession"] + b["possession"] + a["loose"])
            self.assertEqual(a["loose"], b["loose"])
            self.assertEqual(a["unresolved"], b["unresolved"])
            self.assertLessEqual(a["unresolved"], a["loose"])
        for build, n in (("B1572", 58), ("B1692", 62)):
            computed = reference.reference(data["games"], build)
            self.assertEqual(computed, data["builds"][build])
            self.assertEqual(n, computed["games"])
            self.assertEqual(set(computed["ranges"]), set(hockey.NAMES))

    def test_blocks(self):
        roles = tuple([(s, 1, int(i == 4)) for s in (1, -1) for i in range(5)])

        def block(at, period=1, roster=roles, split="train"):
            return Block("G001", split, "1572", 0, at, period, roster, [at])

        rows = [block(0), block(1), block(3), block(4, period=2), block(5, roster=roles[:9]), block(6)]
        self.assertEqual(list(reference.intervals(rows)), [[0, 1], [3], [4], [6]])
        with self.assertRaises(ValueError):
            list(reference.intervals([block(0, split="test")]))
        with self.assertRaises(ValueError):
            reference.build("", [13])

    def test_no_opportunities_means_unknown(self):
        values = hockey.rates(Counter())
        self.assertEqual(set(values), set(hockey.NAMES))
        self.assertTrue(all(v is None for v in values.values()))
        self.assertEqual(hockey.show("consistency", None), "—")

    def test_integrity_guards(self):
        assets.check_assets()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "invalid.npz"
            path.write_bytes(b"read only")
            with self.assertRaises(ValueError):
                assets.weights(path, download=True)
            self.assertEqual(path.read_bytes(), b"read only")
            with self.assertRaises(ValueError):
                assets.weights(path.parent / "absent", download=True)
            game = path.parent / "game"
            with patch.object(install, "CACHE", game / "sub"):
                with self.assertRaises(ValueError):
                    install.check_home(game, path)
            with self.assertRaises(ValueError):
                install.detect(game)
            self.assertFalse(game.exists())
        with self.assertRaises(ValueError):
            install.private_scene(b"", install.SUPPORTED[0])


@unittest.skipUnless(np is not None, "Optional NumPy checks for replay analysis")
class Measures(unittest.TestCase):
    def setUp(self):
        from phl_brains.ctu import tracking

        self.track = tracking.track
        self.roles = [1, 1, 2, 2, 3] * 2
        self.p = np.zeros((75, 6), "f")
        self.b = np.zeros((75, 10, 20), "f")
        self.b[:, :, 5] = 1
        self.b[:, :, 7] = 20
        self.b[:, 0, 7] = 0
        self.p[:, 1] = 0.08
        self.b[:, :, 8] = 0.08

    def read(self):
        return self.track(self.p, self.b, self.roles, details=True)

    def test_replay_flags_stay_binary_and_fallen_players_cannot_control(self):
        rows = []
        for _ in range(8):
            people = [[0] * 29 for _ in range(10)]
            for skater in people:
                skater[7] = 5000
            people[0][7] = 100
            people[0][19] = 1
            people[0][22] = -2
            rows.append([[0, 75, 0, 0, 0, 0], *people])
        p, b = reference.arrays(rows)
        self.assertAlmostEqual(p[0, 1], 0.075)
        self.assertAlmostEqual(b[0, 0, 7], 0.1)
        self.assertEqual(b[0, 0, 22], -2)
        self.assertEqual(b[0, 0, 19], 1)
        self.assertEqual(self.track(p, b, self.roles)["loose"], len(p))
        b[:, 0, 19] = 0
        self.assertEqual(self.track(p, b, self.roles)["loose"], 0)

    def test_close_carry_and_release(self):
        data = self.read()
        self.assertEqual(data["loose"], 0)
        self.assertEqual(data["skaters"][0]["sustained"], 1)
        self.b[4:7, 0, 7] = 1.0
        self.assertEqual(self.read()["loose"], 0)
        self.b[4:11, 0, 7] = 1.0
        self.assertEqual(self.read()["loose"], 7)
        self.b[:, 5, 7] = 0
        self.b[:, 0, 7] = 0
        self.assertEqual(self.read()["loose"], 75)
        self.b[:, 5, 7] = 15
        self.b[:, 0, 19] = 1
        self.assertEqual(self.read()["loose"], 75)

    def test_goalies_and_missing_actors_have_no_skater_control(self):
        self.roles = [1] + [0] * 8 + [3]
        self.b[:, 0, 7] = 2
        self.b[:, 1, 7] = 0
        self.b[:, 9, 7] = 0
        self.assertEqual(self.read()["loose"], 75)
        self.b[:, 9, 7] = 10
        self.b[:, 0, 7] = 0
        self.assertEqual(self.read()["loose"], 0)

    def test_direction_change_requires_blade_and_puck(self):
        # Small high-frequency oscillation, then a single long sweep.
        self.b[::2, 0, 7] = 0.1
        self.assertEqual(self.read()["skaters"][0]["moves"], 0)
        self.b[:, 0, 7] = np.linspace(0, 0.7, 75)
        self.assertEqual(self.read()["skaters"][0]["moves"], 0)
        self.b[:, 0, 7] = np.linspace(-1, 1, 75)
        self.p[:, 0] = self.b[:, 0, 7]
        self.assertEqual(self.read()["skaters"][0]["kept"], 1)
        self.b[:, 0, 7] = 0
        self.p[:, 0] = 0
        self.p[:, 2] = self.b[:, 0, 9] = np.sin(np.arange(75) * 0.2) * 0.7
        self.assertGreaterEqual(self.read()["skaters"][0]["kept"], 3)
        self.b[:, 0, 1] = self.p[:, 2]
        self.assertEqual(self.read()["skaters"][0]["kept"], 0)

    def test_a_completed_pass_is_not_a_failed_carry(self):
        self.b[14:, 0, 7] = 20
        self.b[26:, 1, 7] = 4
        self.p[14:26, 0] = np.linspace(0.4, 3.6, 12)
        self.p[26:, 0] = 4
        data = self.read()
        self.assertEqual(data["skaters"][0]["passes"], 1)
        self.assertEqual(data["skaters"][0]["eligible"], 0)
        self.assertEqual(data["loose"], 12)
        self.assertEqual(data["unresolved"], 0)
        self.b[21, 5, 7] = self.p[21, 0]
        self.assertEqual(self.read()["skaters"][0]["passes"], 0)
        self.b[21, 5, 7] = 20
        self.b[26:, 1, 7] = 20
        self.b[26:, 5, 7] = 4
        data = self.read()
        self.assertEqual(data["skaters"][0]["passes"], 0)
        self.assertEqual(data["unresolved"], 12)

    def test_left_and_right_attacks_score_the_same(self):
        for i, d in ((0, 1), (5, -1)):
            self.b[:, :, 7] = 20
            self.b[:6, i, 7] = 1.4
            self.b[:6, i, 9] = 30 * d
            self.p[:, 0] = 1.4
            self.p[:6, 2] = 30 * d
            self.p[6:, 2] = (30 + np.arange(1, 70) * 0.7) * d
            self.p[6:, 5] = 21 * d
            shots = [x for x in self.read()["events"] if x["kind"] == "shot"]
            self.assertEqual(len(shots), 1)
            self.assertEqual(shots[0]["actor"], i)
            self.assertTrue(shots[0]["target"])
            self.assertTrue(shots[0]["placed"])
            self.assertFalse(shots[0]["corner"])
            self.p[:, 5] = 0

    def test_shot_block_vs_on_target_keeper_save(self):
        from phl_brains.ctu import finish

        n = 75
        p = np.zeros((n, 6), "f")
        p[:, 2] = 30 + np.arange(n) * 0.2
        p[:, 5] = 20
        p[:, 0] = 1.32
        p[:, 1] = 1.43
        p[:, 4] = 1.1
        touches = np.zeros((n, 10), bool)
        iron = np.zeros(n, bool)
        goal = np.zeros(n, int)

        def result():
            return finish.destination(p, touches, iron, goal, 0, 0)

        self.assertTrue(result()["corner"])
        touches[34, 9] = True
        self.assertEqual(result()["result"], "keeper")
        self.assertTrue(result()["onTarget"])
        touches[33, 6] = True
        self.assertFalse(result()["onTarget"])
        touches[33, 6] = False
        p[:, 0] = 2.0
        self.assertFalse(result()["onTarget"])
        iron[10] = True
        self.assertEqual(result()["result"], "iron")
        self.assertFalse(result()["onTarget"])

    def test_release_floor_keeps_a_saved_medium_speed_shot(self):
        from phl_brains.ctu import finish

        raw = np.zeros((115, 623), "f")
        raw[:, 6] = 29 + np.maximum(0, np.arange(115) - 4) * 0.13
        raw[4:, 9] = 13.0
        raw[:, 5] = 0.08
        b = np.zeros((115, 10, 48), "f")
        b[:, 0, 0] = 1
        b[:, 0, 28] = 1.0
        b[:, 0, 24] = 29 - 1.328
        h = np.zeros((115, 10, 8), "f")
        h[4, 0, 1] = 1.2
        h[70, 9, 7] = 1
        (shot,) = finish.attempts(raw, b, h)
        self.assertTrue(shot["onTarget"])
        self.assertTrue(shot["distant"])
        self.assertEqual(shot["result"], "keeper")
        for speed, count in ((9.1, 1), (8.9, 0)):
            raw[4:, 9] = speed
            self.assertEqual(len(list(finish.attempts(raw, b, h))), count)
