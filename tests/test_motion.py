"""A side change needs a moving puck as well as a moving stick."""

import json
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    from phl_brains.ctu import tracking
    from progress import form


class Reels(unittest.TestCase):
    def test_public(self):
        src = Path(__file__).resolve().parents[1] / "docs" / "motion" / "reels.js"
        corpus = json.loads(src.read_text().strip().removeprefix("window.PHL_MOTION=").removesuffix(";"))
        self.assertEqual(corpus["phl"]["data"]["fast"]["n"], 5949)
        for key in ("phl", "filmT", "film", "mixed"):
            examples = corpus[key]["data"]["reels"]
            power = examples["power"]["metric"]
            self.assertTrue(power["target"])
            self.assertGreaterEqual(power["flight"], examples["aim"]["metric"]["flight"])
        self.assertEqual(corpus["filmT"]["data"]["reels"]["power"]["metric"]["key"], "T10.20")
        for name, s in corpus.items():
            data = s["data"]
            self.assertLessEqual(data["fast"]["back"], data["fast"]["across"])
            self.assertLessEqual(data["fast"]["across"], data["fast"]["n"])
            self.assertLessEqual(data["fast"]["n"], data["all"]["n"])
            for key, row in data["reels"].items():
                clip = row["clip"]
                self.assertIn(clip["player"], clip["ids"])
                self.assertEqual(len(clip["puck"]), len(clip["b"]))
                self.assertEqual(row["metric"]["start"], clip["frame"])
                self.assertIn(clip["mark"], range(len(clip["b"])))
                for ice in clip["b"]:
                    self.assertEqual(len(ice), len(clip["ids"]))
                    self.assertTrue(all(len(q) == 7 and all(type(x) == int for x in q) for q in ice))


@unittest.skipIf(np is None, "NumPy needed for motion analysis")
class Form(unittest.TestCase):
    def track(self, n):
        p = np.zeros((n, 6), "f")
        b = np.zeros((n, 10, 20), "f")
        z = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0])
        b[:, 0, 1] = np.arange(n) / 4
        b[:, 0, 5] = 1
        b[:, 0, 3] = 7.5
        b[:, 0, 9] = b[:, 0, 1] + 1.8
        b[:, 0, 7] = np.tile([-0.6, 0.6, -0.6], (n + 2) // 3)[:n]
        b[:, 5, 0] = b[:, 5, 7] = 13
        p[:, :3] = b[:, 0, 7:10]
        p[:, 5] = 7.5
        return p, b, z

    def test_whole_seconds_and_turn(self):
        p, b, z = self.track(89)
        w = list(form.windows(p, b, z, [0]))
        self.assertEqual([m["start"] for m in w], [0, 30])
        self.assertTrue(form.open_ice(w[0]))
        self.assertAlmostEqual(w[0]["forward"], 7.25)
        self.assertGreater(w[0]["changes"], 1)
        b[:, 0, 5] = -1
        b[:, 0, 7] = 0
        p[:, 0] = 0
        self.assertEqual(list(form.windows(p, b, z, [0]))[0]["changes"], 0)

    def test_same_clock_and_pressure(self):
        p, b, z = self.track(90)
        p[12:14, 1] = 0.55
        b[43:51, 5, 7:10] = p[43:51, :3]
        p[61:63, 1] = 1.6
        b[-3:, 0, 19] = 1
        stats = tracking.track(p, b, z)
        periods = form.carries(p, b, z)
        self.assertEqual(stats["skaters"][0]["possession"], sum(e - a for a, e, i in periods if i == 0))
        self.assertFalse(any(a < 43 and e >= 51 for a, e, i in periods))
        self.assertEqual(form.summary([])["travel"], None)

    def test_stick_only_and_noise(self):
        x = np.array([-0.4, -0.1, 0.1, 0.5, 0.04, -0.42])
        self.assertEqual(form.crosses(x, x), 2)
        self.assertEqual(form.crosses(x, x * 0), 0)
        self.assertEqual(form.crosses(x, -x), 0)
        self.assertEqual(form.crosses(x, x * 0.5), 0)

    def test_trajectory_rotation_and_offline(self):
        p, b, z = self.track(60)
        theta = np.pi * 0.32
        R = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        xt, xd = form.relative(p, b, 0)
        for k in ([0, 1], [4, 5], [7, 9]):
            b[:, :, k] = b[:, :, k] @ R
        p[:, [0, 2]] = p[:, [0, 2]] @ R
        t, d = form.relative(p, b, 0)
        self.assertTrue(np.allclose(xt, t, atol=1e-5))
        self.assertTrue(np.allclose(xd, d, atol=1e-5))
        value = form.review([("D01.1", p, b, z, [0])])
        html = form.embed(value)
        self.assertNotIn("<script src=", html)
        self.assertIn("Your player", html)
        self.assertEqual(value["all"]["n"], 2)
