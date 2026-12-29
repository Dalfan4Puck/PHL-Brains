"""Practice pairs must be deterministic and keep the two sets of controls apart."""

import json
import unittest
from pathlib import Path

from examples.handoff import Handoff, ZERO, trace
from phl_brains import FORMAT, blank, compile_brain


def player(*rules, cells=None):
    source = {"format": FORMAT, "name": "Test", "rules": rules}
    if cells is not None:
        source["memory"] = cells
    return compile_brain(json.dumps(source))


def examples():
    body = player(
        {"set": {"drive": 1, "pitch": 38, "yaw": -12, "roll": 1}},
        {"when": "mem.7", "set": {"drive": 0}},
        cells={"0": ["+", "mem.0", 1]},
    )
    wrists = player(
        {"set": {"drive": -1, "strafe": 1, "pitch": 77, "yaw": 82}},
        {"when": "close_control", "set": {
            "roll": ["+", 1, "mem.7"], "pitch": "mem.3", "yaw": ["+", "mem.4", 8],
        }},
    )
    return body, wrists


class TestHandoff(unittest.TestCase):
    def test_inactive_returns_body_controls_and_logs_actual_wrists(self):
        body, wrists = examples()
        action = Handoff(body, wrists).step(blank())
        ref = body.step(blank())
        self.assertEqual(action.controls, ref.controls)
        self.assertEqual(action.assigned, ref.assigned)
        self.assertEqual(action.fired, ref.fired)
        self.assertEqual(action.memory[:8], ref.memory)
        self.assertEqual([action.memory[i] for i in (11, 12, 15)], [38, -12, 1])

    def test_switch_and_memory_on_the_same_decision(self):
        body, wrists = examples()
        pair = Handoff(body, wrists)
        observations = [blank(), {**blank(), "close_control": 1}, blank()]
        log = list(trace(pair, observations))
        self.assertEqual(log, list(trace(pair, observations)))
        self.assertEqual([e[1] for e in log], [False, True, False])
        self.assertEqual([e[2].controls["drive"] for e in log], [1, 0, 1])
        self.assertEqual([e[2].memory[0] for e in log], [1, 2, 3])
        command = log[1][2]
        self.assertEqual(command.controls["roll"], 2)
        self.assertEqual(command.controls["pitch"], 38)
        self.assertEqual(command.controls["yaw"], -4)
        self.assertNotIn("strafe", command.assigned)
        self.assertEqual(pair.step(blank(), ZERO), log[0][2])

    def test_no_switch_option_and_both_brains_bound_to_receipt(self):
        body, wrists = examples()
        pair = Handoff(body, wrists, switch=False)
        self.assertEqual(pair.step({**blank(), "close_control": 1}).controls["drive"], 1)
        self.assertEqual(pair.digest, Handoff(body, wrists, switch=False).digest)
        self.assertNotEqual(pair.digest, Handoff(body, wrists).digest)
        self.assertNotEqual(pair.digest, Handoff(player(), wrists, switch=False).digest)
        self.assertNotEqual(pair.digest, body.digest)

    def test_requires_a_complete_terminal_wrist_rule(self):
        for bad in (player(), player({"set": {"pitch": 1}}),
                    player({"set": {"roll": 1, "pitch": 20, "yaw": -5, "drive": 0}})):
            with self.assertRaises(ValueError):
                Handoff(player(), bad)
        pair = Handoff(*examples())
        with self.assertRaises(ValueError):
            pair.step(blank(), (1,) * 8)

    def test_example_instructions_work_offline(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        pair = Handoff(*(compile_brain((root / (n + ".brain.json")).read_bytes())
                         for n in ("cradle", "tempo")))
        self.assertEqual(len(pair.step(blank()).memory), 16)
