from contextlib import redirect_stdout, redirect_stderr
import io
import json
from math import hypot
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from phl_brains import FORMAT, compile_brain
from phl_brains.__main__ import main, load
from phl_brains.challenge.motion import boards
from phl_brains.practice import samples
from phl_brains.sensors import PEOPLE
from examples import train_gate, tune_edge


class CLI(unittest.TestCase):
    def test_copy_validate_pack_without_overwriting(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            src, out = [str(Path(folder) / f"{x}.json") for x in ("src","out")]
            for cmd in (["init", src], ["check", src], ["try", src], ["pack", src, "-o", out]):
                self.assertEqual(main(cmd), 0)
            self.assertEqual(load(src).digest, load(out).digest)
            self.assertEqual(main(["pack", src, "-o", out]), 1)
            self.assertEqual(main(["init", src]), 1)
            with patch("phl_brains.__main__.fresh"):  # As if the file appeared a moment later.
                self.assertEqual(main(["init", src, "--starter", "rush"]), 1)
            self.assertEqual(load(src).name, "Edge")
            self.assertEqual(err.getvalue(),
                             "".join(f"{x} already exists. Choose another name.\n" for x in (out, src, src)))

    def test_output_errors_are_plain_sentences(self):
        def message(*command):
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main([*command]), 1)
            return err.getvalue().strip()
        with TemporaryDirectory() as folder:
            missing = Path(folder)/"new"
            self.assertEqual(message("init", str(missing/"a.json")),
                             f"There is no folder {missing}. Create it first.")
        for error, text in ((FileExistsError(17, "File exists", "local/ladder"),
                             "local/ladder already exists. Choose another name."),
                            (FileExistsError("Use a fresh folder."), "Use a fresh folder.")):
            with patch("phl_brains.ctu.cli.run", side_effect=error):
                self.assertEqual(message("match", "ladder"), text)

    def test_examples_report_mistakes_without_a_traceback(self):
        with TemporaryDirectory() as folder:
            taken = Path(folder)/"taken.json"
            taken.write_text("mine")
            # The missing pack shows that training stops before it reads or fits anything.
            for name, args, text in (("tune_edge", ["--sprint", "5"], "Choose a sprint threshold"),
                                     ("tune_edge", ["--out", taken], "already exists"),
                                     ("train_gate", ["--out", taken], "already exists"),
                                     ("train_pickup", ["--pack", "1", "--dir", folder, "--out", taken],
                                      "already exists")):
                with self.subTest(name, args=args):
                    run = subprocess.run([sys.executable, "-m", "examples."+name, *map(str, args)],
                                         cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn(text, run.stderr)
                    self.assertNotIn("Traceback", run.stderr)
            self.assertEqual(taken.read_text(), "mine")

    def test_samples_agree_with_themselves(self):
        near = compile_brain(json.dumps(dict(format=FORMAT, name="Near", rules=[
            {"when": ["<", "rival1.distance", 2], "set": {"brake": 1}}])))
        for name, x in samples():
            with self.subTest(name):
                self.assertEqual(near.step(x).fired, ())
                self.assertEqual(x["pressure"], x["rival1.distance"])
                self.assertEqual(x["threat"], min(x[f"rival{i}.stick_gap"] for i in range(1, 5)))
                self.assertEqual(x["mate_gap"], min(x[f"mate{i}.stick_gap"] for i in range(1, 4)))
                for who in ("puck", "goal", "own_goal", *PEOPLE):
                    self.assertAlmostEqual(x[who+".distance"], hypot(x[who+".right"], x[who+".ahead"]))
                    self.assertGreater(boards(x["x"]+x[who+".right"], x["z"]+x[who+".ahead"])[0], 0)
                # The skater faces the far goal, so the sums above are rink positions.
                self.assertEqual(x["attack_ahead"], 1)
                self.assertLessEqual(x["wall.closing"], x["speed"])
                self.assertAlmostEqual(x["wall.distance"], boards(x["x"], x["z"])[0])
        self.assertEqual((name, x["close_control"]), ("stick pressure", 1))

    def test_replay_matches_sequential_decisions(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            src, log = [str(Path(folder) / f"{x}.json") for x in ("brain", "trace")]
            # Slide on every other tick, so a replay that forgets the memory is wrong.
            Path(src).write_text(json.dumps(dict(format=FORMAT, name="Blink", memory={"0": ["not", "mem.0"]},
                                                 rules=[{"set": {"pivot": "mem.0"}}])))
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
        self.assertNotEqual(original.step(x).controls, later.step(x).controls)
        self.assertEqual(len({b.digest for b in (original, later, tune_edge.build(lead=.3), tune_edge.build(push=2))}), 4)
        for change in (dict(sprint=1), dict(lead=.1), dict(push=3)):
            with self.assertRaises(ValueError):
                tune_edge.build(**change)
