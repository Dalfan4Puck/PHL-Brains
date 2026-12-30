"""The lesson of the pass part: rows out of a made-up stretch of play, and weights that the part can read."""
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    from research.brain import passer, passes
    from research.pass_moments import learn, rows
except ModuleNotFoundError:
    np = None


def stretch(n=150):
    """Red's row 0 carries the puck up the ice and passes it at sample 60 to row 1, who has it from about sample 80 on. One rival behind."""
    body = np.zeros((n, 10, 13), "f4")
    t = np.arange(n) / 30
    for i, (x, z, v) in {0: (0, -20, 4), 1: (12, -10, 4), 4: (0, -39, 0), 5: (0, -34, 3), 9: (0, 39, 0)}.items():
        body[:, i, 0], body[:, i, 1], body[:, i, 3], body[:, i, 5] = x, z + v * t, v, 1
        body[:, i, 7], body[:, i, 9], body[:, i, 12] = x, z + v * t + 1.2, v
    puck = np.zeros((n, 6), "f4")
    puck[:, [0, 2]], puck[:, 5] = body[:, 0][:, [7, 9]], 4
    away = body[80, 1, [7, 9]] - puck[60, [0, 2]]
    for k in range(60, 80):
        puck[k, [0, 2]], puck[k, [3, 5]] = puck[60, [0, 2]] + away * (k - 60) / 20, away / 20 * 30
    puck[80:, [0, 2]], puck[80:, 3] = body[80:, 1][:, [7, 9]], 0
    puck[80:, 5] = 4
    roles = np.array([1, 2, 0, 0, 3, 1, 0, 0, 0, 3])
    return passes.Clip(puck, body, roles)


@unittest.skipIf(np is None, "needs NumPy and PyTorch")
class Moments(unittest.TestCase):
    def test_who_has_had_it_for_how_long(self):
        self.assertEqual(rows.held([-1, 2, 2, -1, 2, 1, 1]).tolist(), [0, 0, 1, 0, 3, 0, 1])

    def test_rows_say_what_came(self):
        g = stretch()
        log = np.array([[50, 0, 3, 0, 1]], float)                 # his log: at decision 50 he chose the pass to seat 1
        table, him, mate, how, ok = (np.concatenate(x) for x in zip(*rows.rows(g, np.zeros((g.n, 10, 7)), np.ones(10), 1000, 301, 0, log)))
        c = {k: table[:, i] for i, k in enumerate(rows.NAMES)}
        self.assertEqual((him.shape[1:], mate.shape[1:], how.shape[1:]), ((21,), (4, 16), (4, 6, 8)))
        self.assertTrue(np.isfinite(him).all() and np.isfinite(mate).all() and np.isfinite(how).all())
        self.assertTrue((ok[c["seat"] == 0] == [False, True, False, False]).all())        # only row 1 is there to pass to
        plan = (c["planned"] == 1) & (c["plan_wait"] >= 0)
        self.assertTrue(plan.any() and (c["plan_to"][plan] == 1).all() and (c["t"][plan] <= 50).all())
        leaves = c["wait"] >= 0
        self.assertTrue(leaves.any() and (c["to"][leaves] == 1).all() and (c["arrived"][leaves] == 1).all())

    def test_a_lesson_gives_weights_for_the_part(self):
        rng, n = np.random.default_rng(0), 900
        table = np.zeros((n, len(rows.NAMES)), "f4")
        c = {k: i for i, k in enumerate(rows.NAMES)}
        table[:, c["source"]] = np.r_[np.full(500, 3), np.full(100, 91), np.full(300, 1000)]
        table[:, c["leg"]] = np.r_[np.arange(600) % 8, np.where(np.arange(300) < 200, 300, 600) + np.arange(300) % 8]
        table[:, c["to"]], table[:, c["wait"]] = 1, rng.integers(0, 15, n)
        table[:, c["speed"]], table[:, c["arrived"]], table[:, c["after3"]] = 15, rng.integers(0, 2, n), rng.normal(0, .05, n)
        ok = np.tile([False, True, True, False], (n, 1))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rows.npz"
            np.savez(path, table=table, him=rng.normal(size=(n, 21)), mate=rng.normal(size=(n, 4, 16)), how=rng.normal(size=(n, 4, 6, 8)), ok=ok, NAMES=np.array(rows.NAMES))
            data = learn.read([path])
        x = learn.Lesson(data, 10)
        m = x.teach()
        begin, keep, there = x.say(m)
        self.assertTrue(np.allclose(begin.sum(1), 1, atol=1e-5) and np.isfinite(keep).all())
        self.assertLess(begin[:, [1, 4]].max(), 1e-6)                # nobody is there
        pack = {k: np.asarray(v, float) for k, v in x.scale.items()}
        for name, part in (("arrive", x.arrive), ("pair", m.pair), ("alone", m.alone), ("keep", m.keep), ("out", [m.out])):
            for k, q in enumerate(q for q in part if isinstance(q, torch.nn.Linear)):
                pack |= {f"{name}_{k}_w": q.weight.detach().numpy().astype(float), f"{name}_{k}_b": q.bias.detach().numpy().astype(float)}
        soon, _, gain, _ = passer.judge(pack, data["him"], data["mate"], data["how"], data["ok"], x.game)
        w = x.held                                                   # a game to learn from is judged by an arrival net that has not seen it
        np.testing.assert_allclose(soon[w], (begin[:, 1:] * ok)[w], atol=1e-5)
        np.testing.assert_allclose(gain[w][ok[w]], (there - keep[:, None])[w][ok[w]], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
