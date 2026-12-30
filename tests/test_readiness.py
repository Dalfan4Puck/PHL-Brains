"""Check matched counts, timing and strictly local scoring without a game install."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs NumPy")
class ReadinessTest(unittest.TestCase):
    def test_distinct_releases(self):
        import numpy as np
        from research.readiness.rank import count

        d = np.array([[59, 0, 1, 1], [59, 1, 1, 1], [59, 1, 0, 0], [60, 0, 1, 0]])
        self.assertEqual(count(d, np.ones(4, bool)), dict(frames=4, positive=3, releases=2, hard=1))
        self.assertEqual(count(d, d[:, 1] > 0), dict(frames=2, positive=1, releases=1, hard=1))

    def test_lead_and_end(self):
        import numpy as np
        from research.readiness.observations import targets

        speed = np.arange(19) * 2
        y, f, episode = targets(19, [8, 17], speed, 5)
        self.assertEqual(list(np.flatnonzero(y == 6)), list(range(5)))
        self.assertEqual(list(np.flatnonzero(f)), list(range(9, 14)))
        self.assertEqual(episode, 7)
        with self.assertRaises(ValueError):
            targets(19, [8, 11], speed, 0)
        with self.assertRaises(ValueError):
            targets(19, [18], speed, 0)

    def test_equal_work(self):
        import numpy as np
        from research.readiness.rank import ap, top, threshold

        x = np.array([0.5, 0.1, 0.8, 0.1])
        y = np.array([1, 0, 0, 1], bool)
        np.testing.assert_array_equal(top(x, 2), [1, 0, 1, 0])
        self.assertEqual(top(x, 3).sum(), 3)
        self.assertAlmostEqual(threshold(x, 2), 0.3)
        self.assertAlmostEqual(ap(x, y), 0.5)
        self.assertAlmostEqual(ap(np.ones_like(x), y), 0.5)
        with self.assertRaises(ValueError):
            top(x, 5)

    def test_comparison_never_fits_model(self):
        import numpy as np
        from research.readiness.run import train

        rng = np.random.default_rng(401)
        d = rng.normal(size=(80, 53))
        d[:, 0] = np.repeat([65, 87, 90, 120], 20)
        d[:, 1] = np.arange(len(d)) % 2
        d[:, 2] = np.arange(len(d)) % 3
        a, t = train(d)
        d[40:, 1:] = 200
        d[20:40, 2:4] = 50
        b, u = train(d)
        np.testing.assert_array_equal(a[-1], b[-1])
        self.assertEqual(t, u)

    def test_rank_uses_only_the_present(self):
        import numpy as np
        from phl_brains import FIELDS
        from research.readiness.observations import current, signals
        from research.readiness.rank import assess, read, logit

        p = np.array([[7.9, 0.08, 28.76, 0, 0, 6.0]] * 3)
        b = np.zeros((len(p), 29))
        b[:, :2] = (7.0, 27.26)
        b[:, 5] = 1.0
        b[:, 7:10] = (8.85, 0.08, 28.76)
        z = current(p, b, 1.0, 1.0)
        z[:, 32] = np.hypot(z[:, 30], z[:, 31])
        model, t = read()
        before = logit(signals(z), *model)
        p[1:] = 10
        b[1:] = 0
        after = logit(signals(current(p, b, 1.0, 1.0)), *model)
        self.assertEqual(before[0], after[0])
        x = dict(zip(FIELDS, z[0]))
        prob, flag = assess(x, (model, t))
        self.assertAlmostEqual(prob, 1 / (1 + np.exp(-before[0])))
        self.assertEqual(flag, before[0] > t)
        x["fallen"] = 1.0
        self.assertIsNone(assess(x, (model, t)))

    def test_short_list(self):
        import json
        from pathlib import Path
        import numpy as np
        from research.readiness.small import MOST, NAMES, held_out

        folder = Path("research/readiness")
        saved = json.loads((folder / "small.json").read_text(encoding="utf-8"))
        self.assertEqual([p["signal"] for p in saved["picked"]], [NAMES[p["column"]] for p in saved["picked"]])
        self.assertEqual(len(saved["model"]["columns"]), MOST)
        page = (folder / "README.md").read_text(encoding="utf-8")
        for name, label in (("first 3", "3 signals"), ("first 5", "5 signals"), ("first 8", "**8 signals**")):
            row = next(line for line in page.splitlines() if line.startswith(f"| {label} |")).replace("*", "")
            best = saved["G090-120"][name]
            self.assertIn(f"| {best['top_tenth']['releases']} | {best['top_tenth']['hard']} |", row)
            self.assertIn(f"{100 * best['average_precision']:.2f}%", row)
        # A signal that only names the game is worth nothing when whole games are held out.
        rng = np.random.default_rng(8)
        games = np.repeat(np.arange(20), 50)
        y = (rng.random(len(games)) < np.repeat(rng.random(20), 50)).astype(float)
        useful = y + rng.normal(size=len(y)) / 3
        x = np.column_stack([games * 1.0, useful])
        self.assertLess(held_out(x, y, games, [0]) + 0.2, held_out(x, y, games, [1]))
        names = (games[:, None] == np.arange(20)).astype(float)                 # with moments instead of games left out this would score 0.6
        self.assertLess(held_out(names, y, games, list(range(20))), y.mean())
