import json
import unittest
from pathlib import Path

from examples.retrieval.route import build
from phl_brains import compile_brain
from phl_brains.sensors import blank

ROOT = Path(__file__).resolve().parents[1]


def rink(x, z, px, pz, direction=1, hand=1):
    return {
        **blank(),
        "attack_ahead": direction,
        "hand": hand,
        "x": x,
        "z": z,
        "puck.right": (px - x) * direction,
        "puck.ahead": (pz - z) * direction,
        "puck.distance": ((px - x) ** 2 + (pz - z) ** 2) ** 0.5,
        "wall.distance": 6,
        "threat": 4,
        "mate1.distance": 120,
        "stamina": 0.8,
        "puck.height": 0.076,
    }


class Paths(unittest.TestCase):
    def test_digest(self):
        player = build()
        source = (ROOT / "examples/route.brain.json").read_bytes()
        self.assertEqual(player.canonical, compile_brain(source).canonical)
        self.assertEqual(player.digest, "7e2ddff18fbb9da82b3747f2161f9ee3fc99f2ec81d988e0db7259dd49ab4f44")
        old = json.loads((ROOT / "examples/gather.brain.json").read_bytes())
        new = json.loads(source)
        self.assertEqual(new["network"]["layers"], old["network"]["layers"])
        self.assertEqual(new["rules"], old["rules"])

    def test_crossings_both_nets_and_both_hands(self):
        for end in (1, -1):
            for side in (-1, 1):
                for hand in (1, -1):
                    g = build()
                    ready = g.step(rink(0.2 * side, end * 39, 0, end * 43, end, hand))
                    self.assertEqual(ready.memory[7], 1)
                    self.assertGreater(ready.memory[5] * side * end, 3)
                    around = g.step(rink(3.2 * side, end * 40.6, 0, end * 43, end, hand), ready.memory)
                    self.assertGreater(around.memory[6], 3.5)
                    free = g.step(rink(3 * side, end * 42.9, 0, end * 43, end, hand), around.memory)
                    self.assertEqual(free.memory[7], 0)
                    return_way = g.step(rink(0.2 * side, end * 43, 0, end * 38, -end, hand), free.memory)
                    self.assertEqual(return_way.memory[7], 1)

    def test_bend_digest_and_geometry(self):
        path = build(bend=True)
        before = build()
        disk = (ROOT / "examples/bend.brain.json").read_bytes()
        self.assertEqual(path.canonical, compile_brain(disk).canonical)
        self.assertEqual(path.digest, "34c163c32348c4c4a120a0f01428417358ab77f0e8f5d12a64e6c96d9fd56a85")
        self.assertEqual(
            json.loads(path.canonical)["network"]["layers"],
            json.loads(before.canonical)["network"]["layers"],
        )
        for x, z, a, b, direction in [
            (6.8, 41.6, -3.9, 41.5, 2),
            (2.5, 39.4, -2.3, 39.9, -2),
            (-6.9, 41.8, 3.8, 40, 2),
        ]:
            for end in [1, -1]:
                for hand in [-1, 1]:
                    obs = rink(x, end * z, a, end * b, end, hand)
                    if abs(x) >= 6.7:
                        self.assertEqual(path.step(obs).memory[7], 0)
                        # The direct approach enters the steering region after 30 cm.
                        obs = rink(x * 0.95, end * z, a, end * b, end, hand)
                    step = path.step(obs)
                    self.assertEqual(step.memory[7], direction)
                    plan = path.step(obs, step.memory)
                    self.assertLess(plan.memory[5] * x * end, 0)
                    self.assertGreater(plan.memory[6] * direction, 0)
                    self.assertEqual(
                        path.step(rink(a, end * b, a, end * b, end, hand), plan.memory).memory[7], 0
                    )
        self.assertEqual(path.step(rink(3, 35, -3, 36)).memory[7], 0)

    def test_other_states_keep_gather_actions(self):
        old = compile_brain((ROOT / "examples/gather.brain.json").read_bytes())
        new = build()
        for obs in (
            rink(0.2, 35, 0.2, 36),
            rink(8, 39, 9, 44),
            rink(-3, 12, 1, 35),
            rink(-1, -44, 0, -43),
            {**rink(1, 38, 1, 43), "mate1.distance": 4},
        ):
            a = old.step(obs)
            b = new.step(obs)
            for _ in range(5):
                self.assertEqual(a.controls, b.controls)
                self.assertEqual(a.assigned, b.assigned)
                a = old.step(obs, a.memory)
                b = new.step(obs, b.memory)
