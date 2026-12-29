"""Regression checks for time spent slow, near the boards and away from play."""

import json
import unittest
from pathlib import Path

from phl_brains.ctu import cli
from progress import movement


def film(x, z=0, n=33, puck=(0, 0), side=0, speed=0):
    rows = []
    for k in range(n):
        r = [puck[0], 0, puck[1]] + [0] * 40
        pos = 3 + side * 20
        r[pos : pos + 2] = [x, z + k * speed]
        rows.append(r)
    return rows


class TestMovement(unittest.TestCase):
    def test_clearance_and_rounded_corners(self):
        self.assertEqual(list(movement.stops(film(2100), 0)), [(3, 30)])
        self.assertFalse(list(movement.stops(film(-2099), 0)))
        self.assertTrue(list(movement.stops(film(0, -4500), 0)))
        self.assertFalse(list(movement.stops(film(1200, 3890), 0)))
        self.assertTrue(list(movement.stops(film(-1800, -4190), 0)))

    def test_short_turns_moving_and_near_puck_are_excluded(self):
        self.assertFalse(list(movement.stops(film(2200, n=32), 0)))
        self.assertFalse(list(movement.stops(film(2200, speed=5), 0)))
        self.assertFalse(list(movement.stops(film(2200, puck=(1800, 0)), 0)))
        self.assertTrue(list(movement.stops(film(2200, puck=(1799, 0)), 0)))
        frames = film(2200, n=64)
        frames[33][0] = 1810
        self.assertEqual(list(movement.stops(frames, 0)), [(3, 30), (34, 30)])

    def test_entry_identity_tracks_color_and_solo_trials(self):
        red, blue = film(2199), film(2156, side=1, n=63)
        record = movement.summarize([red, blue], False)
        self.assertEqual(list(map(movement.clock, record)), [3, 0])
        record = movement.summarize([blue, red], False)
        self.assertEqual(list(map(movement.clock, record)), [0, 3])
        record = movement.summarize([red, red], True)
        self.assertEqual(list(map(movement.clock, record)), [1, 1])

    def test_stride_is_an_independent_single_command_experiment(self):
        root = Path(__file__).resolve().parents[1]
        edge = json.loads((root / "phl_brains/starters/edge.brain.json").read_bytes())
        example = root / "examples/stride.brain.json"
        experiment = json.loads(example.read_bytes())
        self.assertEqual(edge["rules"][2]["set"]["pivot"], 1)
        edge["name"] = "Stride"
        edge["rules"][2]["set"]["pivot"] = 0
        self.assertEqual(edge, experiment)
        self.assertEqual(
            cli.entry(str(example)).digest,
            "8d930c2544cce6b8367efe07b079995a81479d9843d16f30e3a64dc0390be4f2",
        )
