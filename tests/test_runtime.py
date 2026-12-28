import json
import math
import unittest

from phl_brains import BrainError, CONTROLS, FIELDS, FORMAT, LIMIT, blank, compile_brain
from phl_brains.__main__ import starter
from phl_brains.practice import samples


def brain(**overrides):
    value = dict(format=FORMAT, name="Example", rules=[])
    return compile_brain(json.dumps({**value, **overrides}))


def run(observation=None, **assign):
    return brain(rules=[{"set": assign}]).step(observation or blank())


class Rules(unittest.TestCase):
    def test_observations_are_complete(self):
        self.assertEqual(len(set(FIELDS)), 160)
        for _, x in samples():
            self.assertEqual(set(FIELDS), x.keys())
        with self.assertRaises(BrainError):
            brain().step({**blank(), "future": 1})

    def test_outlet_passes_house_controls_through(self):
        for _, x in samples():
            z = compile_brain(starter("outlet")).step(x)
            self.assertEqual(z.controls, {k: x["base."+k] for k in CONTROLS})
            self.assertEqual(z.assigned, set())

    def test_defaults_and_shortcuts(self):
        edge = compile_brain(starter("edge"))
        result = {name: edge.step(x) for name, x in samples()}
        self.assertEqual(result["loose puck"].controls["sprint"], 1.)
        self.assertEqual(result["low energy"].controls["sprint"], 0.)
        self.assertEqual(result["stuck"].controls["pivot"], 1.)
        self.assertEqual(result["fast wall"].controls["brake"], 1.)
        self.assertEqual(result["stick pressure"].assigned, set())

    def test_assignments_in_a_rule_are_simultaneous(self):
        rules = [{"set": {"drive": 1, "strafe": "out.drive"}},
                 {"when": "out.drive", "set": {"brake": 1}}]
        out = brain(rules=rules).step(blank())
        self.assertEqual([out.controls[k] for k in ("drive", "strafe", "brake")], [1, 0, 1])
        self.assertEqual(out.fired, (1, 2))

    def test_memory_advances_once_and_is_private(self):
        p = brain(memory={"0": ["+", 1, "mem.0"], "1": "mem.0"},
                  rules=[{"set": {"pivot": "mem.0"}}])
        first = p.step(blank())
        second = p.step(blank(), first.memory)
        self.assertEqual(first, p.step(blank()))
        self.assertEqual(second.memory[:2], (2., 1.))
        self.assertEqual(first.controls["pivot"], 0.)
        self.assertEqual(second.controls["pivot"], 1.)

    def test_control_ranges(self):
        q = run(strafe=-.5, drive=.5, sprint=.5, pivot=.499, brake=5, roll=-4.6, pitch=-99, yaw=199)
        self.assertEqual(list(q.controls.values()), [-1, 1, 1, 0, 1, -4, -25, 92.5])

    def test_safe_arithmetic(self):
        q = run(pitch=["/", 4, 0], yaw=["*", 5000, 5000], drive=["sqrt", -7],
                pivot=["if", ["not", 0], 2, 0], roll=["hypot", 3, 4])
        self.assertEqual(list(q.controls.values()), [0, 0, 0, 1, 0, 4, 0, 92.5])

    def test_network_uses_previous_memory(self):
        p = brain(network={"inputs": ["speed", "mem.0"], "layers": [
            {"weights": [[1, -1]], "bias": [1], "activation": "tanh"}]},
            rules=[{"set": {"yaw": "net.0"}}], memory={"0": 1})
        a = p.step(blank())
        b = p.step(blank(), a.memory)
        self.assertAlmostEqual(a.controls["yaw"], math.tanh(1))
        self.assertEqual(b.controls["yaw"], 0.)

    def test_every_starter_round_trips(self):
        for name in ("rush", "outlet", "edge"):
            p = compile_brain(starter(name))
            other = compile_brain(p.canonical)
            self.assertEqual(other.digest, p.digest)
            for _, x in samples():
                self.assertEqual(other.step(x), p.step(x))


class Validation(unittest.TestCase):
    def test_input_size_and_structure(self):
        for blob in (b"", b"[]", b"\xff", b"[" * 1024, b" " * (LIMIT+1), b'{"name":1,"name":2}',
                     b"NaN", b"Infinity", b"9" * 6000):
            with self.assertRaises(BrainError):
                compile_brain(blob)

    def test_no_extra_channels(self):
        for patch in (dict(name="<unsafe>"),dict(rules={"set": {}}),
                      dict(future=1),dict(name=""),dict(format="future"),
                      dict(memory={"8": 1}),dict(rules=[{"set": {"other": 1}}]),
                      dict(rules=[{"set": {"drive": 1}}]*33)):
            with self.assertRaises(BrainError):
                brain(**patch)

    def test_expression_bounds(self):
        for expr in ("missing", "net.0", [], ["sum", 1, 2], ["+", 1], [[], 1],
                     "mem.8", 10001, float("nan"), True, None, "rival1.stamina"):
            with self.assertRaises(BrainError):
                run(drive=expr)
        deep = 1
        for _ in range(13):
            deep = ["abs", deep]
        with self.assertRaises(BrainError):
            run(strafe=deep)
        wide = 1
        for _ in range(9):
            wide = ["+", wide, wide]
        with self.assertRaises(BrainError):
            run(yaw=wide)

    def test_network_shape_limits(self):
        layer = dict(weights=[[1]], bias=[0], activation="linear")
        for value in (dict(inputs=[], layers=[layer]), dict(inputs=[0], layers=[]),
                      dict(inputs=[0], layers=[layer]*4), dict(inputs=[0,0], layers=[layer]),
                      dict(inputs=["net.0"], layers=[layer]),
                      dict(inputs=[0],layers=[dict(layer, bias=[1, 2])]),
                      dict(inputs=[0],layers=[dict(layer, activation="unknown")])):
            with self.assertRaises(BrainError):
                brain(network=value)

    def test_spaces_and_order_do_not_change_the_digest(self):
        p = brain()
        q = compile_brain(json.dumps(dict(rules=[], name="Example", format=FORMAT), indent=4))
        self.assertEqual(q.digest, p.digest)
