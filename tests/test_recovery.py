"""Causal skating checks independent of native game installations."""

from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    np = None
else:
    from phl_brains import CONTROLS, FIELDS
    from examples import handoff
    from research.teamplay import exit, film, lanes, lessons, recovery, replay, train, FEATURES


@unittest.skipIf(np is None, "Install NumPy")
class TestRecovery(unittest.TestCase):
    def example(self):
        row = replay.fixture("1v1-g", "D03")[0][0][0]
        x = dict(zip(FEATURES, row.tolist(), strict=True))
        x.update({"base." + k: 0.0 for k in CONTROLS})
        x.update(
            {
                "x": 1.88,
                "z": 39.3,
                "speed": 0.06,
                "vr": 0.0,
                "vf": 0.06,
                "puck.distance": 6.0,
                "stick.gap": 5.0,
                "fallen": 0,
                "close_control": 0,
            }
        )
        self.assertEqual(set(x), set(FIELDS))
        return x

    def test_release_feet_for_possession_and_shots(self):
        for module in (exit, lanes):
            x = self.example()
            keys = np.array([0.0, 1.0, 1.0, 0.0, 0.0], "f")
            state = module.INITIAL
            old = x["attack_right"], x["attack_ahead"]
            for k in range(5):
                x["time"] = k / 30
                u, active, state = module.intervene(x, state, old, keys, False)
                self.assertEqual(len(state), len(module.INITIAL))
                self.assertEqual(active, k == 4)
            for i in range(88):
                x["time"] += 1 / 30
                out, take, state = module.intervene(x, state, old, keys, False)
                self.assertEqual(len(state), len(module.INITIAL))
                self.assertTrue(np.isin(out[:2], [-1, 0, 1]).all())
                self.assertTrue(np.isin(out[2:], [0, 1]).all())
            for extra, busy in [
                ({}, True),
                ({"fallen": 1}, False),
                ({"close_control": 1}, False),
                ({"stick.gap": 0.4}, False),
                ({"puck.distance": 1.6}, False),
            ]:
                u, active, after = module.intervene(dict(x, **extra), state, old, keys, busy)
                self.assertFalse(active)
                self.assertEqual(after[1], 0)
                np.testing.assert_array_equal(u, keys)

    def test_legal_shapes_and_weight_hash(self):
        model, paths = lanes.bank()
        self.assertEqual(len(model), 11)
        self.assertEqual(paths.shape, (149, 9, 5))
        x = self.example()
        obs = np.array([x[k] for k in FEATURES], "f")
        z, ids, first, prior = lanes.human(obs, np.zeros(5, "f"), 0.0, 1.0)
        self.assertEqual(z.shape, (58, 9, 5))
        self.assertEqual(first.shape, (5,))
        self.assertEqual(prior.shape, ids.shape)
        self.assertTrue(np.isfinite(prior).all())
        with TemporaryDirectory() as folder:
            p = Path(folder) / "local.npz"
            np.savez_compressed(p, **model)
            m, u = lanes.load(p, lanes.digest(p))
            np.testing.assert_array_equal(u, paths)
            with self.assertRaises(ValueError):
                lanes.load(p, "0" * 64)
            bad = dict(model)
            bad["sd"] = np.zeros_like(model["sd"])
            np.savez_compressed(p, **bad)
            with self.assertRaises(ValueError):
                lanes.load(p, lanes.digest(p))

    def test_only_training_games(self):
        self.assertEqual(len(lessons.FIT), 41)
        self.assertEqual(len(lessons.VALIDATE), 5)
        self.assertFalse(set(lessons.FIT) & set(lessons.VALIDATE))
        self.assertEqual(lessons.IDS, tuple(range(59, 105)))
        with self.assertRaises(ValueError):
            train.load("unused", [1])

    def test_no_interference_in_open_ice(self):
        for lanes_mode in [False, True]:
            policy = exit.Exit(lanes=lanes_mode)
            active = exit.Flow(hands="active")
            x = self.example()
            x.update(x=0.0, z=0.0, speed=4.0)
            a = b = handoff.ZERO
            for k in range(3):
                x["time"] = k / 30
                player, baseline = policy.step(x, a), active.step(x, b)
                a, b = player.memory, baseline.memory
                self.assertEqual(player.controls, baseline.controls)
                self.assertEqual(player.fired, baseline.fired)
                self.assertEqual(player.assigned, baseline.assigned)

    def test_attribution_requires_matching_world(self):
        a = dict(commands=np.zeros((4, 10, 12)), ticks=np.zeros((13, 619)), wrists=np.zeros((13, 10, 4)))
        b = {k: v.copy() for k, v in a.items()}
        self.assertEqual(recovery.divergence(a, b, 0), ("same", None))
        b["commands"][2, 0, 0] = 1.0
        b["ticks"][7, 0] = 1.0
        self.assertEqual(recovery.divergence(a, b, 0), ("skating", 2))
        b["ticks"][6, 0] = 1.0
        self.assertEqual(recovery.divergence(a, b, 0), ("physics", 2))
        b["ticks"][6, 0] = 0.0
        b["commands"][2, 0, 6] = 0.01
        self.assertEqual(recovery.divergence(a, b, 0), ("other", 2))
        b["wrists"][0, 1, 0] = 1.0
        self.assertEqual(recovery.divergence(a, b, 0), ("physics", 2))

    def test_measurement_definitions(self):
        mask = np.array([1, 0, 1, 1, 1, 0], bool)
        self.assertEqual(film.beginning(mask, 1, 3), 1)
        self.assertIsNone(film.beginning(mask, 1, 4))
        a = dict(commands=np.zeros((4, 10, 12)), ticks=np.zeros((13, 619)))
        b = a["ticks"][:, 19:619].reshape(-1, 10, 60)
        a["ticks"][:, 4] = 8
        b[:, 0, 53] = 1
        b[:2, 0, 11] = 3
        a["commands"][1, 0, 1] = 1.0
        events = recovery.events(a, 0)
        self.assertEqual(events["atNet"].sum(), 11)
        self.assertEqual(events["pushing"].sum(), 4)
        a["ticks"][:, 4] = 1.0
        self.assertFalse(recovery.events(a, 0)["stalled"].any())
