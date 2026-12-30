"""The house player's comments on people's games: the right men, the right orders, and nothing from a game that tests somebody."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import torch
    from phl_brains.ctu.openings import Opening
    from research.brain import comments, corpus
except ImportError:
    torch = None


def weights():
    from phl_brains.ctu import assets
    try:
        return assets.weights(None)
    except Exception:
        return None


@unittest.skipUnless(torch, "PyTorch is not installed")
class CommentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = tempfile.TemporaryDirectory()
        corpus.build(Path(cls.home.name) / "lessons", smoke=True)
        cls.lessons = Path(cls.home.name) / "lessons"
        cls.names = [p.stem for p in sorted(cls.lessons.glob("[GE][0-9]*.npz"))]
        cls.book = corpus.Corpus(cls.lessons, games=cls.names)

    @classmethod
    def tearDownClass(cls):
        cls.home.cleanup()

    def drawn(self, small, n=12, count=48, lead=6):
        with mock.patch.multiple(comments, COUNT=count, LEAD=lead):
            found = [comments.draw(self.book, np.random.default_rng([5, k]), small) for k in range(6 * n)]
        return [w for w in found if w is not None][:n]

    def test_small_line_ups_keep_the_men_who_play(self):
        def both(book, rng):                            # remember the window as it was before anybody left
            w = whole(book, rng)
            seen.append(w and {k: np.copy(v) for k, v in w.items()})
            return w
        whole, seen, found = comments.film, [], []
        with mock.patch.multiple(comments, COUNT=48, LEAD=6, film=both):
            for k in range(40):
                w = comments.draw(self.book, np.random.default_rng([5, k]), 1.)
                if w is not None:
                    found.append((seen[-1], w))
        self.assertGreater(len({comments.lineup(b["roles"]) for _, b in found}), 6)
        for a, b in found:
            here, was = b["roles"] > 0, a["roles"] > 0
            np.testing.assert_array_equal(a["puck"], b["puck"])
            self.assertTrue(here[4] == was[4] and here[9] == was[9])
            self.assertFalse(b["body"][:, ~here].any() or b["flag"][:, ~here].any() or b["hand"][~here].any())
            self.assertFalse(b["mask"].reshape(-1, 8)[:, ~here[comments.SKATERS]].any())
            for side in (0, 5):
                men = np.flatnonzero(here[side:side + 4])
                np.testing.assert_array_equal(men, np.arange(len(men)))      # no holes, as in the starts of the game
                self.assertTrue(len(men) and b["roles"][side] == 1)
                far = np.linalg.norm(b["body"][b["lead"], side + men, :2] - b["puck"][b["lead"], [0, 2]], axis=-1)
                self.assertTrue((np.diff(far) >= 0).all())
            old = {}
            for i in np.flatnonzero(here):              # every man is one of the film, with his own orders and his own hand
                k, = [j for j in np.flatnonzero(was) if np.array_equal(a["body"][:, j], b["body"][:, i])]
                old[k] = i
                self.assertEqual(a["hand"][k], b["hand"][i])
                if i % 5 < 4:
                    of = lambda w, j: w["controls"][:, j // 5, j % 5]
                    np.testing.assert_array_equal(of(a, k), of(b, i))
            play = set(np.unique(a["owner"][a["lead"]:])) - {-1, 4, 9}
            self.assertLessEqual(play, set(old))

    def test_what_a_file_holds(self):
        for w in self.drawn(1., 4):
            T, n = len(w["puck"]) + w["first"], len(w["puck"]) - w["lead"]
            rng = np.random.default_rng(1)
            said = rng.uniform(-1, 1, (T, 10, 12)).astype("f4")
            t = comments.tape(w)
            self.assertEqual({len(a) for a in t.values()}, {T})
            aim, known = w["controls"].reshape(-1, 8, 8)[:-1, :, 6:], (w["mask"] & w["sure"]).reshape(-1, 8)[:-1]
            np.testing.assert_array_equal(t["extra"][w["first"] + 1:, comments.SKATERS, :2][known], aim[known])
            with mock.patch("research.brain.house.answers", return_value=(said, np.zeros((T, 10), "i1"))), \
                    mock.patch.multiple(comments, LEAD=6, lone=lambda *a: []):
                s = comments.comment(None, w)
            self.assertEqual([s[k].shape for k in ("puck", "body", "flag", "hand", "roles", "body_past", "flag_past", "controls", "mask", "played")],
                             [(n, 6), (n, 10, 13), (n, 10, 7), (10,), (10,), (3, 10, 13), (3, 10, 7), (n, 2, 4, 8), (n, 2, 4), (n, 2, 4, 8)])
            np.testing.assert_array_equal(np.concatenate((s["body_past"], s["body"])), w["body"][w["lead"] - 3:])
            np.testing.assert_array_equal(s["played"], w["controls"][w["lead"]:])
            there = (w["roles"].reshape(2, 5)[:, :4] > 0)
            np.testing.assert_array_equal(s["controls"].reshape(n, 8, 8), said[-n:, comments.SKATERS, :8] * there.reshape(8, 1))
            np.testing.assert_array_equal(s["mask"], w["mask"][w["lead"]:])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "c00-000000.npz"
                comments.write(path, s, w)
                self.assertEqual([p.name for p in Path(folder).iterdir()], [path.name])
                with np.load(path, allow_pickle=False) as z:
                    facts = json.loads(str(z["facts"]))
                    self.assertTrue(facts["comment"] and facts["game"] == w["game"] and facts["link"] == [])
                    np.testing.assert_array_equal(z["mask"], s["mask"])
                self.assertEqual(comments.table(folder, lambda text: None)["all"][0], 1)
                with self.assertRaises(ValueError):
                    comments.write(path, s | {"controls": s["controls"] * np.nan}, w)

    def test_link_speaks_for_a_man_who_is_alone(self):
        with mock.patch.object(comments, "LINEUPS", ((1, 3),)):
            w = next(w for w in self.drawn(1., 6, 20) if (w["roles"][:4] > 0).sum() == 1)
        t, first = comments.tape(w), comments.PAST - 1
        orders, busy = np.zeros((len(t["f"]), 10, 12), "f4"), np.zeros((len(t["f"]), 10), "i1")
        orders[:, :, 6] = 60
        play = Opening("film", "film", 0, t["f"][:first + 1], t["b"][:first + 1], w["roles"].astype("i4"), t["spin"][0])
        self.assertEqual(comments.lone(t, play, orders, busy, first, 890), [0])
        self.assertTrue(np.isin(orders[first:, 0, :2], (-1, 0, 1)).all() and np.isin(orders[first:, 0, 2:5], (0, 1)).all())
        self.assertTrue(np.isin(busy[first:, 0], (1, 6)).all() and np.isfinite(orders).all())
        self.assertFalse(orders[:, 1:, :5].any() or busy[:, 1:].any())      # the others keep the house player
        calm = busy[first + 1:, 0] == 1             # he turns the blade from where it is in the film, not from where he had it in mind
        self.assertLessEqual(np.abs(orders[first + 1:, 0, 5] - t["b"][first + 1:, 0, 35])[calm].max(initial=0), 1)

    def test_no_comment_on_a_game_that_tests_somebody(self):
        shut = {f"G{i:03d}" for i in (*range(85, 90), *range(105, 151))}
        self.assertFalse(shut & set(comments.GAMES))
        calls = []
        with tempfile.TemporaryDirectory() as folder, mock.patch("phl_brains.ctu.cli.numerics", lambda: calls.append("numerics")), \
                mock.patch.object(comments, "low", lambda: calls.append("low")):
            (Path(folder) / "G086.npz").write_bytes(b"")
            self.assertEqual(comments.watch(Path(folder) / "out", folder, say=lambda text: None)[0], 0)
        self.assertEqual(calls, ["numerics", "low"])        # numerics() asks Windows for the class of the game, low() has the last word

    def test_he_ends_with_the_loop_that_started_him(self):
        with tempfile.TemporaryDirectory() as folder:
            clock = Path(folder) / "clock.json"
            self.assertFalse(comments.gone(Path(folder) / "comments"))      # started by hand
            clock.write_text("{}", encoding="utf-8")
            self.assertFalse(comments.gone(Path(folder) / "comments"))
            os.utime(clock, (time.time() - 400,) * 2)
            self.assertTrue(comments.gone(Path(folder) / "comments"))

    def test_a_file_is_long_enough_for_a_long_lesson(self):
        from research.brain import learn
        self.assertGreaterEqual(comments.COUNT, 4 * learn.T)

    @unittest.skipUnless(torch and weights(), "The house weights are not installed")
    def test_he_speaks(self):
        from phl_brains.ctu import cli, house
        cli.numerics()
        w = next(w for w in self.drawn(1., 6, 20) if (w["roles"].reshape(2, 5)[:, :4] > 0).sum(1).max() > 1)
        with mock.patch.object(comments, "LEAD", 6):
            s = comments.comment(house.load(), w)
        self.assertGreater(s["mask"].sum() / s["here"].sum(), .5)
        self.assertTrue(np.isin(s["controls"][..., [2, 3, 4]], (0, 1)).all() and np.isin(s["controls"][..., :2], (-1, 0, 1)).all())


if __name__ == "__main__":
    unittest.main()
