"""The fixed lists of shifts: the same for everybody, fair from every beginning, and far away from all lessons."""
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
if np is not None:
    from research.brain import fixed as lists
    from research.brain import openings as deck
    from research.brain import starts as lib


@unittest.skipUnless(np, "NumPy is not installed")
class FixedTests(unittest.TestCase):
    def test_nobody_changed_a_list(self):
        self.assertEqual(set(lists.FIXED), set(lists.LISTS))
        for name, is_ in lists.FIXED.items():
            self.assertEqual(lists.fingerprint(name), is_, name)            # if this fails, somebody changed a list
            with self.assertRaises(ValueError):
                lists.make(name)

    def test_every_beginning_is_fair(self):
        for name in ("hands", "hundred"):
            d = lists.stored(name)
            line, side = d["line"], d["side"].astype(int)
            more = np.array([np.sign(a - b) for a, b in map(lib.lineup, line)]) * (1 - 2 * side)
            for k in range(0, len(line), 10):
                ten = dict(zip(line[k:k + 10].tolist(), side[k:k + 10].tolist()))
                self.assertEqual(set(ten), set(lists.TEN))
                self.assertEqual((sum(ten.values()), (more[k:k + 10] > 0).sum(), (more[k:k + 10] < 0).sum()), (5, 3, 3))
                if k % 20:                                                   # the next ten turn it round
                    self.assertEqual(ten, {q: 1 - s for q, s in before.items()})
                before = ten
            self.assertLessEqual(abs(np.cumsum(1 - 2 * side)).max(), 1)
            self.assertLessEqual(abs(np.cumsum(np.where(d["focus"] // 5 == side, 1, -1))).max(), 4)      # who is at the puck
            kinds = (d["kind"][:, None] == np.array(list(deck.MIX))).astype(float)
            self.assertLess(abs(np.cumsum(kinds - kinds.mean(0), 0)).max(), 2.5)
        self.assertEqual(set(lists.stored("ladder")["line"]), {"1v1"})

    def test_far_from_lessons_and_from_each_other(self):
        rows = [(int(g), int(t), split) for split in deck.SETS for g, t in zip(deck.stored(split)["game"], deck.stored(split)["tick"])]
        for name in lists.LISTS:
            d = lists.stored(name)
            self.assertLessEqual(set(d["game"].tolist()), set(deck.SETS["learn"]) - set(lib.EXAM))
            for g, t in zip(d["game"].tolist(), d["tick"].tolist()):
                self.assertFalse([r for r in rows if r[0] == g and abs(r[1] - t) < deck.APART], (name, g, t))
                rows.append((g, t, name))

    def test_openings_come_one_by_one(self):
        for name, (_, _, word, _) in lists.LISTS.items():
            some = list(lists.fixed(name, 2))
            self.assertEqual([number for number, *_ in some], [1, 2])
            for _, line, side, play in some:
                self.assertTrue(play.id.startswith(f"{word}{line}-G") and side in (0, 1))
                self.assertEqual(tuple(int((play.roles[a:a + 4] > 0).sum()) for a in (0, 5)), lib.lineup(line))
        self.assertEqual(some[0][3].digest(), next(lists.fixed("ladder"))[3].digest())
        for wrong in (("hands", 121), ("hands", 0), ("more", 1)):
            with self.assertRaises(ValueError):
                next(lists.fixed(*wrong))


if __name__ == "__main__":
    unittest.main()
