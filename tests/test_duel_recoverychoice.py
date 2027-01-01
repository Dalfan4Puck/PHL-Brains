"""Different wrist paths for the same contest. Held decisions cannot enter a fit."""

import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc

from research.duel import recoverychoice as pick, denial as d, repoke


def attempt():
    scores = np.zeros((3, d.N + 1, len(repoke.FIELDS)), "f")
    scores[..., repoke.FIELDS.index("clock")] = 400
    return dict(
        route=np.array([[1, 4, 3], [7, 4, 2], [3, 4, d.INSPECTED]]),
        x=np.zeros((3, 159), "f"),
        choices=np.zeros((3, d.N, 50), "f"),
        changes=np.ones((3, d.N + 1)),
        scores=scores,
        step=np.ones(3),
        side=np.zeros(3),
        translated=np.zeros(3),
    )


class StrokeChoice(unittest.TestCase):
    def test_menu_and_style(self):
        q = np.random.default_rng(812).normal(size=(3, d.N, 50)).astype("f")
        both = pick.menu(q)
        self.assertEqual(both.shape, (3, 2 * d.N - 1, 51))
        np.testing.assert_array_equal(both[:, : d.N, :50], q)
        np.testing.assert_array_equal(both[:, d.N :, :50], q[:, 1:])
        self.assertTrue((both[:, : d.N, 50] == 0).all() and (both[:, d.N :, 50] == 1).all())
        np.testing.assert_array_equal(both[:, [0, *range(d.N, 2 * d.N - 1)]], pick.tag(q, True))

    def test_shared_training_weight_and_exclusions(self):
        a, b = attempt(), attempt()
        *_, games, w = pick.prepare((a, b))
        self.assertEqual(games.tolist(), [1, 1])
        self.assertEqual(w.tolist(), [0.5, 0.5])
        b["scores"][0, 3, repoke.FIELDS.index("nearRisk")] = 1
        *_, games, w = pick.prepare((a, b))
        self.assertEqual(w.tolist(), [1])

    def test_matching_control_and_choice(self):
        a, b = attempt(), attempt()
        b["choices"][1, 3, 18] = 0.8
        i, j, counts = pick.common(a, b)
        self.assertEqual(counts["check"], dict(both=1, aligned=0))
        self.assertEqual(i.tolist(), [0])
        b["scores"][0, 2, repoke.FIELDS.index("own")] = 0.5
        b["scores"][0, 0, repoke.FIELDS.index("own")] = 0.1
        q = pick.compare(a, b, i, j, [d.N + 1], np.array([True]))
        self.assertEqual(q["straight_first"]["margin"], 2)
        self.assertEqual(q["curve_first"]["margin"], 1.6)
        q = pick.compare(a, b, i, j, [0], np.array([True]))
        self.assertEqual(q["curve_first"]["margin"], 0)
        self.assertFalse(pick.passes(q))
        b["scores"][0, -1, repoke.FIELDS.index("goal")] = -1
        self.assertFalse(len(pick.common(a, b)[0]))

    def test_clear_is_contextual(self):
        a = attempt()["scores"][:, 0]
        a[1, repoke.FIELDS.index("nearRisk")] = 1
        a[:, repoke.FIELDS.index("clearedFull")] = 1
        self.assertGreater(pick.worth(a)[1, 0], pick.worth(a)[0, 0])
        a[1, repoke.FIELDS.index("goal")] = -1
        self.assertLess(pick.worth(a)[1, 0], pick.worth(a)[0, 0])
