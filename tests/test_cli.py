from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phl_brains.__main__ import main, load
from phl_brains.practice import samples
from examples import train_gate, tune_edge


class CLI(unittest.TestCase):
    def test_copy_validate_pack_without_overwriting(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            src, out = [str(Path(folder) / f"{x}.json") for x in ("src","out")]
            for cmd in (["init", src], ["check", src], ["try", src], ["pack", src, "-o", out]):
                self.assertEqual(main(cmd), 0)
            self.assertEqual(load(src).digest, load(out).digest)
            self.assertEqual(main(["pack", src, "-o", out]), 1)
            self.assertEqual(main(["init", src]), 1)

    def test_replay_matches_sequential_decisions(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            src, log = [str(Path(folder) / f"{x}.json") for x in ("brain", "trace")]
            main(["init", src, "--starter", "rush"])
            frames = [x for _, x in samples()]
            Path(log).write_text("".join(json.dumps(x)+"\n" for x in frames))
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["replay", src, "--log", log]), 0)
            p, m = load(src), (0.,)*8
            for x, raw in zip(frames, output.getvalue().splitlines(), strict=True):
                expected = p.step(x, m)
                self.assertEqual(expected.controls, json.loads(raw)["actions"])
                m = expected.memory

    def test_neural_example(self):
        b = train_gate.build()
        self.assertIsNotNone(b.network)
        for sample, x in samples():
            result = b.step(x)
            if sample == "loose puck":
                self.assertEqual(result.controls["sprint"], 1.)
            if sample == "low energy":
                self.assertEqual(result.controls["sprint"], 0.)

    def test_tune(self):
        original = tune_edge.build()
        later = tune_edge.build(.95)
        x = next(samples())[1]
        self.assertNotEqual(original.digest, later.digest)
        self.assertNotEqual(original.step(x).controls, later.step(x).controls)
