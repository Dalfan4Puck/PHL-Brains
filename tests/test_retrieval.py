"""Reproduce the standalone entry and the 1v1 recovery measurements."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from phl_brains import compile_brain
from phl_brains.sensors import blank
from progress import retrieval as races

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
except ImportError:
    torch = None

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def skater(name):
    return compile_brain((EXAMPLES / f"{name}.brain.json").read_bytes())


def loose():
    return {
        **blank(),
        "hand": 1,
        "attack_ahead": 1,
        "stamina": 0.9,
        "mate1.distance": 120,
        "puck.height": 0.07,
        "puck.ahead": 5,
        "puck.distance": 5,
        "threat": 5,
        "wall.distance": 10,
        "base.pitch": 39,
        "base.yaw": -6,
    }


class Demo(unittest.TestCase):
    def test_published_actors(self):
        self.assertEqual(
            skater("gather").digest, "f65ce082830cca1cf683f1d1ec66204abe43081cc889b92673a100b1eedb3143"
        )
        self.assertEqual(
            skater("glide").digest, "1c195f3bc1761ffa1e2ca954c278b39b14bc823d9faed374d7cb7acc5ff88132"
        )

    def test_gather_eases_in_and_releases_the_wrists(self):
        g = skater("gather")
        first = g.step(loose())
        self.assertEqual(
            first.assigned, {"strafe", "drive", "sprint", "pivot", "brake", "pitch", "roll", "yaw"}
        )
        self.assertEqual((first.controls["pitch"], first.controls["yaw"]), (44, 1))
        second = g.step({**loose(), "time": 1 / 30}, first.memory)
        self.assertEqual((second.controls["pitch"], second.controls["yaw"]), (49, 8))
        left = g.step({**loose(), "hand": -1})
        self.assertEqual(left.controls["yaw"], -12)
        for key, val in [("threat", 1.4), ("puck.height", 0.42)]:
            contested = g.step({**loose(), key: val})
            self.assertEqual(contested.assigned, {"strafe", "drive", "sprint", "pivot", "brake"})
        self.assertFalse(skater("glide").step(loose()).assigned & {"pitch", "roll", "yaw"})

    def test_boundaries_and_handoff(self):
        baseline = skater("stride")
        for name, delay in [("gather", 9), ("glide", 13)]:
            g = skater(name)
            for key, val in [
                ("mate1.distance", 8),
                ("fallen", 1),
                ("puck.speed", 8.5),
                ("close_control", 1),
            ]:
                obs = {**loose(), key: val}
                self.assertEqual(g.step(obs).controls, baseline.step(obs).controls)
                self.assertEqual(g.step(obs).assigned, baseline.step(obs).assigned)
            memory = g.step({**loose(), "close_control": 1}).memory
            for k in reversed(range(delay)):
                decision = g.step(loose(), memory)
                self.assertEqual(decision.assigned, baseline.step(loose()).assigned)
                memory = decision.memory
                self.assertEqual(memory[2], k)
            self.assertIn("drive", g.step(loose(), memory).assigned)

    def test_intervals_include_edges(self):
        self.assertEqual(list(races.stretches([1, 1, 0, 1, 0, 1, 1, 1], 2)), [(0, 2), (5, 3)])
        self.assertEqual(list(races.stretches([], 1)), [])


@unittest.skipUnless(np is not None, "optional NumPy")
class PickupClock(unittest.TestCase):
    def test_wait_clock_and_open_entry(self):
        p = np.zeros((61, 6))
        dist = np.full((61, 2), 4.9)
        gap = np.full_like(dist, 1.0)
        self.assertEqual(races.waits(p, dist, gap), [(0, 61)])
        p[29, 3] = 1
        self.assertEqual(races.waits(p, dist, gap), [(30, 31)])
        gap[30, 1] = 0.88
        self.assertEqual(races.waits(p, dist, gap), [(31, 30)])
        dist[31] = 5
        self.assertFalse(races.waits(p, dist, gap))
        dist[[6, 10, 17, 24, 31, 38], 0] = 2
        gap[17, 1] = 0.5
        p[24, 1] = 0.4
        p[38, 3] = 8
        self.assertEqual(list(races.entries(dist, p[:, 3], p[:, 1], gap, 0)), [6, 31])
        self.assertFalse(list(races.entries(dist, p[:, 3], p[:, 1], gap, 1)))

    def test_first_contact_and_retention_boundaries(self):
        taps = np.zeros((180, 10), bool)
        owner = np.full(180, -1)

        def score(start=5):
            return races.first_control(start, 5, taps, owner)

        self.assertEqual(score(6), "short")
        taps[130, 5] = True
        self.assertEqual(score(), "miss")
        taps[129, 5] = True
        owner[129:148] = 5
        owner[149:168] = 5
        self.assertEqual(score(), "touch")
        owner[148] = 5
        self.assertEqual(score(), "kept")
        taps[129, 0] = True
        self.assertEqual(score(), "lost")
        taps[129, 0] = False
        taps[8, 4] = True
        self.assertEqual(score(), "lost")
        taps[:] = False
        taps[5, 5] = True
        owner[:] = -1
        owner[36:56] = 5
        self.assertEqual(score(), "touch")
        owner[35] = 5
        self.assertEqual(score(), "kept")


@unittest.skipUnless(torch is not None and np is not None, "optional CPU training dependencies")
class TrainingData(unittest.TestCase):
    def test_split_and_reflection(self):
        from examples.retrieval.model import samples

        for tag, n in (("fit", 20409), ("check", 4792)):
            x, y = samples(tag)
            self.assertEqual(tuple(x.shape), (2 * n, 12))
            self.assertEqual(tuple(y.shape), (2 * n, 3))
            self.assertTrue(
                torch.equal(x[:n] * torch.tensor([-1, 1, -1, 1, 1, 1, 1, -1, 1, 1, 1, 1]), x[n:])
            )
            self.assertTrue(torch.equal(y[:n] * torch.tensor([-1, 1, -1]), y[n:]))
        with tempfile.TemporaryDirectory() as tmp:
            for raw in (b"1,2,3", b"0," * 14 + b"nan", b"0," * 14 + b"30"):
                (Path(tmp) / "fit.csv.gz").write_bytes(gzip.compress(raw))
                with self.assertRaises(ValueError):
                    samples("fit", tmp)

    def test_trainer_matches_both_hands_at_inference(self):
        from examples.retrieval import entry, model, train

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(925)
            actor = model.net(train.WIDTH, 32, 5)
            ref = skater("gather")
            saved = json.loads(ref.canonical)
            for layer, weights in zip(
                (actor[0], actor[2], actor[4]), saved["network"]["layers"], strict=True
            ):
                layer.load_state_dict(
                    {"weight": torch.tensor(weights["weights"]), "bias": torch.tensor(weights["bias"])}
                )
            g = compile_brain(json.dumps(entry.ready(actor)))
            p, v, s = train.tiles(40)
            s[:, 4:] = 0.0
            dist = torch.linalg.vector_norm(p, dim=1)
            closing = (p * (s[:, :2] - v)).sum(1) / dist
            with torch.no_grad():
                actions = train.act(actor(train.feat(p, v, s)), 1)
            for j, (x, z) in enumerate(p.tolist()):
                for hand in (-1, 1):
                    right, forward = v[j].tolist()
                    lat, spd, w, stamina = s[j, :4].tolist()
                    obs = {
                        **loose(),
                        "hand": hand,
                        "puck.right": hand * x,
                        "puck.ahead": z,
                        "puck.distance": float(dist[j]),
                        "puck.closing": float(closing[j]),
                        "puck.vr": hand * right,
                        "puck.vf": forward,
                        "vr": hand * lat,
                        "vf": spd,
                        "stamina": stamina,
                    }
                    memory = (hand * w / 30, 1, 0, 0, 0, 0, 0, 0)
                    out = g.step(obs, memory).controls
                    self.assertEqual(out, ref.step(obs, memory).controls)
                    expected = actions[j].round().tolist()
                    expected[0] *= hand
                    self.assertEqual(
                        [out[key] for key in ("strafe", "drive", "sprint", "pivot", "brake")], expected
                    )

    def test_rollout_has_a_finite_policy_gradient(self):
        from examples.retrieval import model, train

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            plant = model.net(12, 48, 3, 3).requires_grad_(False)
            actor = model.net(train.WIDTH, 32, 5)
            loss, hit = train.roll(actor, plant, 4, 16, 1, 1)
            loss.backward()
            self.assertTrue(0 <= hit <= 1)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(
                all(v.grad is not None and torch.isfinite(v.grad).all() for v in actor.parameters())
            )
            self.assertGreater(float(actor[0].weight.grad.abs().sum()), 0)
            self.assertTrue(all(v.grad is None for v in plant.parameters()))
