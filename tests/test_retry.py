"""A launch problem before the first observation must not advance a player's random generator."""

import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    from research.duel import run
except ImportError as exc:
    raise unittest.SkipTest("Needs NumPy and PyTorch") from exc


class Reset(unittest.TestCase):
    def test_only_selected_keys_and_rebuild_on_empty_boot(self):
        seeds = []

        class Agent:
            def __init__(self, seed):
                self.seed = seed

            def reset(self):
                self.seed += 1000

        class Team:
            def __init__(self, *args):
                pass

            def new(self, model, seed):
                return Agent(seed)

        def enter(dest, op, seconds, red, blue, record):
            red.reset()
            blue.reset()
            seeds.append([red.seed, blue.seed])
            dest.mkdir(parents=True)
            if len(seeds) == 1:
                raise RuntimeError("Offline host failed to start. Test")
            side = dict(controlTicks=0, shots=0, gf=0)
            for i in (0, 1):
                record(0, i, np.zeros((4, 152), "f"), None, None)
            return dict(teams=[side, side])

        data = dict(game=[61, 62], tick=[18, 20], kind=["facing", "trailing"])
        roster = [(data, 0, 0, "0000-red", 18), (data, 1, 1, "0001-blue", 82)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "Team", Team),
            patch.object(run, "leg", enter),
            patch.object(run, "schedule", return_value=roster),
            patch.object(run.openings, "built", return_value=SimpleNamespace(id="1v1-G062-20")),
            patch("builtins.print"),
        ):
            args = SimpleNamespace(
                brain=None,
                wrist=None,
                carrier="six",
                defender="six",
                source=None,
                group="exchange",
                both=True,
                parts=1,
                shard=0,
                count=99,
                start=0,
                seconds=9,
                dest=Path(tmp),
                only=["0001-blue"],
            )
            run.run(args)
            self.assertEqual(seeds, [[1083, 1082], [1083, 1082]])
            self.assertFalse((args.dest / "0000-red").exists())
            self.assertTrue((args.dest / "0001-blue.empty-0").is_dir())
            args.only = ["0009-red"]
            with self.assertRaises(ValueError):
                run.run(args)
