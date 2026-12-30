"""Guard the distinction between changing the goalie observations and the actual rink."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace


@unittest.skipUnless(find_spec("numpy"), "Uses NumPy")
class Pickup(unittest.TestCase):
    def test_reach_versus_retention(self):
        import numpy as np

        from research.response.compare import race, reception

        owner = np.full(280, -1)
        touch = np.zeros((280, 10, 2))
        owner[20:31] = 5
        touch[20, 5] = [1, 1]
        touch[80, 0] = [1, 0.002]
        owner[80:151] = 0
        self.assertEqual(reception(owner, touch, 0), {"anyContact": 1, "controlledHit": 0, "heldFromHit": 0})
        touch[199, 0] = [1, 0.004]
        owner[199:249] = 0
        self.assertEqual(race(owner, touch, 0)["lost2s"], 1)
        self.assertEqual(reception(owner, touch, 0)["heldFromHit"], 1)
        owner[200] = -1
        self.assertEqual(reception(owner, touch, 0)["heldFromHit"], 0)
        self.assertEqual(reception(owner, touch, 5)["heldFromHit"], 0)

    @unittest.skipUnless(find_spec("torch"), "Loads practice openings")
    def test_view_leaves_the_physical_match_unchanged(self):
        import numpy as np

        from research.brain import openings
        from research.response.deflections import Goalies, restore, sight

        source = openings.finished(10)
        self.assertEqual(source.id, "1v1-G079-9583")
        args = source.b[-4:, 0], source.f[-1, 4:10], -2.0
        base = restore(*args)
        g = Goalies("view")
        self.assertTrue(np.array_equal(g.home, source.b[-1, [4, 9]]))
        for l, r in zip(base, restore(*args, g), strict=True):
            np.testing.assert_array_equal(l, r)
        b, f = base[:2]
        before = b.copy()
        x, r = sight(SimpleNamespace(), b[-1], b[0], f[4:10], 0)
        y, s = sight(SimpleNamespace(goalies=g), b[-1], b[0], f[4:10], 0)
        np.testing.assert_array_equal(r, s)
        np.testing.assert_array_equal(b, before)
        self.assertTrue((x[0, [130, 142]] == 120).all())
        self.assertTrue((y[0, [130, 142]] < 100).all())
        for mode, seats in [("one", [9]), ("two", [4, 9])]:
            lineup = Goalies(mode)
            live = restore(*args, lineup)[0]
            np.testing.assert_array_equal(live[:, 0], b[:, 0])
            np.testing.assert_array_equal(np.flatnonzero(live[-1, :, 0]), [0] + seats)
            np.testing.assert_array_equal(np.flatnonzero(np.asarray(lineup.roles) == 3), seats)
