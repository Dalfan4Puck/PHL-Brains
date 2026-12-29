"""Check the hands, training split, motion log and deployed player together."""

import hashlib
import unittest
from pathlib import Path

from phl_brains import compile_brain
from phl_brains.sensors import blank

try:
    import numpy as np
except ImportError:
    np = None

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def player(name):
    return compile_brain((EXAMPLES / f"{name}.brain.json").read_bytes())


def carrying(hand):
    return {
        **blank(),
        "hand": hand,
        "vf": 6.8,
        "attack_ahead": 1.0,
        "speed": 6.8,
        "stamina": 0.8,
        "puck.right": -0.7 * hand,
        "puck.ahead": 1.9,
        "puck.distance": 2.025,
        "puck.height": 0.08,
        "puck.vf": 6.9,
        "puck.speed": 6.9,
        "stick.right": -0.92 * hand,
        "stick.ahead": 1.96,
        "stick.height": 0.04,
        "stick.vf": 6.8,
        "stick.gap": 0.22,
        "pressure": 10.0,
        "threat": 7.0,
        "wall.distance": 9.0,
        "goal.ahead": 38.0,
        "goal.distance": 38.0,
        "close_control": 1.0,
        "mate1.distance": 120.0,
        "base.pitch": 41.0,
        "base.yaw": -14 * hand,
        "base.roll": -2 * hand,
    }


class HandOff(unittest.TestCase):
    def test_frozen_player(self):
        self.assertEqual(
            player("tempo").digest, "6605b3a1af4c1b63cb3fb41450e906f469fbe9668812ffa836900571d2921609"
        )

    def test_retrieval_matches_gather(self):
        tempo = player("tempo")
        gather = player("gather")
        for sign in (-1, 1):
            obs = carrying(sign)
            obs.update({"close_control": 0.0, "puck.ahead": 5.25, "puck.distance": 5.45, "stick.gap": 3.4})
            left = right = (0.0,) * 8
            for n in range(8):
                obs["time"] = n / 30
                a = tempo.step(obs, left)
                b = gather.step(obs, right)
                self.assertEqual(a.controls, b.controls)
                self.assertEqual(a.assigned, b.assigned)
                left, right = a.memory, b.memory

    def test_sweep_rate_and_mirror(self):
        t = player("tempo")

        def step(hand):
            a = carrying(hand)
            d = t.step(a)
            self.assertGreater(d.memory[6], 0)
            r = t.step(a, d.memory)
            self.assertTrue({"pitch", "yaw", "roll"}.issubset(r.assigned))
            for field, limit in [("yaw", 17), ("pitch", 11.5), ("roll", 1)]:
                self.assertLessEqual(abs(r.controls[field] - d.controls[field]), limit + 0.00001)
            for condition in [
                {"threat": 0.7},
                {"wall.distance": 0.4},
                {"goal.distance": 9.0},
                {"fallen": 1.0},
                {"stick.gap": 2.4},
            ]:
                off = t.step({**a, **condition}, r.memory)
                self.assertFalse(set(off.assigned) & {"pitch", "yaw", "roll"})
            return r.controls

        plus, minus = step(1), step(-1)
        for key in ["yaw", "roll", "pitch"]:
            self.assertAlmostEqual(plus[key], minus[key] * (1 if key == "pitch" else -1))


@unittest.skipUnless(np is not None, "NumPy for motion data")
class Examples(unittest.TestCase):
    def test_training_games(self):
        from examples.hands import data

        ids, q = data.load()
        self.assertEqual((ids[:, 0] < 115).sum(), 3988)
        self.assertEqual(set(ids[:, 0]), set(range(59, 121)))
        self.assertEqual(set(ids[:, 1]), {-1, 1})
        self.assertTrue(np.all(q[:, :, 0] == q[:, :1, 0]))
        self.assertTrue(np.all(np.isin(q[:, :, 0], [-1, 1])))
        # Trajectories contain physical inputs and previously observed poses. No contact labels.
        self.assertEqual(q.shape, (4264, 21, len(data.COLUMNS)))
        self.assertAlmostEqual(float(np.median(q[:, :, 12].max(1))), 0.415, places=4)

    def test_100hz_trace_and_30hz_viewer(self):
        from examples.hands import film
        from progress import form

        src = EXAMPLES / "hands" / "tempo.npz"
        self.assertEqual(
            hashlib.sha256(src.read_bytes()).hexdigest(),
            "9691bd645bfd9043397f81eb8173c08122be6380dd874978b31588d1aeae1afd",
        )
        stats, t, w = film.load(src)
        self.assertEqual(len(t), 128)
        self.assertEqual(np.sum(stats[:, 3] >= 2), 119)
        self.assertEqual(np.sum(stats[:, 2] > 0), 128)
        self.assertLessEqual(np.max(np.abs(np.diff(w[:, :, 0], axis=1))), 1.0)
        for summary, a in zip(stats, t, strict=True):
            # Check crossings independently of the recorded summary.
            keep = (
                (a[:, 6] > 0)
                & (np.abs(a[:, 0]) > 0.25)
                & (np.abs(a[:, 2]) > 0.25)
                & (a[:, 2] * a[:, 0] > 0)
            )
            self.assertEqual(summary[3], np.count_nonzero(np.diff(np.sign(a[keep, 2]))))
            self.assertTrue(np.any((a[:, 8] * a[:, 6]) > 0) and np.any((a[:, 9] * a[:, 6]) > 0))
        view = form.review(film.clips(t), solo=True)
        self.assertEqual(view["fast"]["back"], 69)
        self.assertEqual(view["fast"]["n"], 123)
        self.assertEqual(view["shots"]["n"], 0)
        self.assertTrue(form.packaged()["tempoDrill"]["drill"])
        self.assertEqual(view["fast"], form.packaged()["tempoDrill"]["data"]["fast"])
        for mode, clip in view["reels"].items():
            self.assertEqual(clip["clip"], form.packaged()["tempoDrill"]["data"]["reels"][mode]["clip"])


if __name__ == "__main__":
    unittest.main()
