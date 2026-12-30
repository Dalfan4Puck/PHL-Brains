"""matches.py: whole swings of the house player from LEVEL's matches, and how swing.taught finds a whole swing by what he was busy with."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


def quiet(T=120):
    """A shift of 2 against 2 in which nothing happens: house.sheet's shapes, and busy."""
    s = dict(puck=np.zeros((T, 6), "f4"), body=np.zeros((T, 10, 13), "f4"), flag=np.zeros((T, 10, 7), "i1"), hand=np.ones(10, "f4"), roles=np.array([1, 1, 0, 0, 3] * 2),
             time=np.arange(T, dtype="f4") / 30, remaining=np.arange(T, dtype="f4")[::-1] / 30, body_past=np.zeros((3, 10, 13), "f4"), flag_past=np.zeros((3, 10, 7), "i1"),
             controls=np.zeros((T, 2, 4, 8), "f4"), mask=np.ones((T, 2, 4), bool))
    s["body"][..., 7:10] = s["body_past"][..., 7:10] = 50         # all blades far from the puck
    return s, np.zeros((T, 2, 4), "i1")


def swing_at(s, busy, a, side, j, kind=6):
    busy[a:a + 12, side, j] = kind
    s["controls"][a:a + 12, side, j, 7] = np.linspace(8, 96, 12)


@unittest.skipUnless(torch, "PyTorch is not installed")
class WholeSwings(unittest.TestCase):
    def test_what_he_is_busy_with_says_which_words_are_a_swing(self):
        from research.brain import swing
        s, busy = quiet()
        swing_at(s, busy, 20, 0, 1), swing_at(s, busy, 40, 1, 0, 2), swing_at(s, busy, 60, 0, 0), swing_at(s, busy, 72, 0, 0), swing_at(s, busy, 90, 1, 1), swing_at(s, busy, 90, 0, 1)
        s["mask"][95, 1, 1] = False                             # the stick did not follow
        s["controls"][90:102, 0, 1, 7] /= 4                     # a small one
        s["played"] = s["controls"].copy()
        self.assertEqual(sorted(swing.taught(s, busy)), [(29, 0, 1, 6), (49, 1, 0, 2), (69, 0, 0, 6), (81, 0, 0, 6)])
        s["played"][25, 0, 1, 7] += 5                           # somebody else had the stick
        self.assertEqual(sorted(swing.taught(s, busy)), [(49, 1, 0, 2), (69, 0, 0, 6), (81, 0, 0, 6)])

    def test_a_shot_from_a_free_road_stays_a_lesson(self):
        """The words of the way are out, those of the shot at its end are not."""
        from research.brain import apprentice as a, stale
        s, busy = quiet()
        s["puck"][:, 2] = np.linspace(5, 15, 120)
        s["body"][:, 0, 1], s["body"][:, 0, 7:10] = s["puck"][:, 2] - 1, s["puck"][:, :3] + [0, 0, .1]
        s["body"][:, 5, 0], s["body"][:, 6, 0] = 50, 50
        swing_at(s, busy, 60, 0, 0)
        s["played"] = s["controls"].copy()
        road = stale.roads(s["puck"], np.concatenate([s["body_past"], s["body"]]), np.concatenate([s["flag_past"], s["flag"]]), s["roles"])
        self.assertTrue(road[60:72, 0, 0].all())
        out = a.Shelf({}, out=["loose", "roads"]).ready(dict(s), {}, busy)
        self.assertEqual(out["swings"], [(69, 0, 0, 6)])
        self.assertTrue(out["mask"][60:72, 0, 0].all())
        self.assertFalse((out["mask"] & road)[:60].any() or (out["mask"] & road)[72:].any())

    def test_roads_only_retain_complete_teacher_strokes(self):
        from unittest.mock import patch
        from research.brain import apprentice as a, swing
        for source, intact, kind, expected in (
            (0, True, "advice", True),
            (1, True, "advice", True),
            (0, False, "advice", False),
            (2, True, "advice", False),
            (swing.READ, True, "advice", False),
            (0, True, "comments", False),
        ):
            with self.subTest(source=source, intact=intact, kind=kind):
                s, busy = quiet()
                swing_at(s, busy, 40, 0, 0, kind=2)
                s["played"] = s["controls"].copy()
                if not intact:
                    s["played"][43, 0, 0, 7] += 4
                road = np.zeros_like(s["mask"])
                road[20:60, 0, 0] = True
                gave = np.zeros_like(busy)
                gave[40:52, 0, 0] = source
                with patch("research.brain.stale.roads", return_value=road):
                    out = a.Shelf({}, out=["roads"]).ready(s, {}, busy, gave, kind)
                self.assertEqual(out["swings"], [(49, 0, 0, 2)] if expected else [])
                self.assertEqual(out["mask"][road].sum(), 12 if expected else 0)
                self.assertTrue(out["not_ours"][road].all())

    def test_a_swing_in_our_seat_is_a_whole_lesson(self):
        """One that the teacher gave right after our man got the puck, when Link's words stand in the file for its first half, and one of our own shooter."""
        from unittest.mock import patch
        from research.brain import apprentice as a, swing
        s, busy = quiet()
        swing_at(s, busy, 0, 0, 1), swing_at(s, busy, 40, 1, 0), swing_at(s, busy, 60, 0, 0)
        s["played"], gave = s["controls"].copy(), np.zeros_like(busy)
        gave[0:12, 0, 1] = gave[40:52, 1, 0] = 1
        s["controls"][40:45, 1, 0], busy[40:45, 1, 0] = 3, 1            # Link's words
        s["controls"][60:72, 0, 0], busy[60:72, 0, 0], gave[60:72, 0, 0] = 5, 1, swing.OWN
        with patch.object(swing, "became", lambda s, gave: [((0, 0, 60, 72), dict(kind="shot"))]):
            out = a.Shelf({}, out=["loose", "roads"]).ready(dict(s), {"loose_word": "link"}, busy, gave)
        self.assertEqual(sorted(out["swings"]), [(9, 0, 1, 6), (49, 1, 0, 6), (69, 0, 0, 6)])
        for t, side, j in ((0, 0, 1), (40, 1, 0), (60, 0, 0)):
            np.testing.assert_array_equal(out["controls"][t:t + 12, side, j], s["played"][t:t + 12, side, j])
        self.assertEqual(int(busy.max()), 6)                            # the marks of the file stay as they are

    def test_a_lesson_has_no_more_passes_than_shots(self):
        from research.brain import apprentice as a
        s, busy = quiet(400)
        for k in range(1, 10):
            swing_at(s, busy, 30 * k, 0, 0, 2)
        swing_at(s, busy, 310, 1, 1, 6)
        s["played"], shelf = s["controls"].copy(), a.Shelf({})
        shelf.add("advice", "advice/0001", shelf.ready(s, {}, busy))
        self.assertEqual(len(shelf.swings), 10)
        x = shelf.batch("advice", 400, 48, mirror=0, swings=True)
        self.assertAlmostEqual(float((x.heavy[:, 1::2, 1] > 1).any(0).float().mean()), .5, delta=.08)


@unittest.skipUnless(torch, "PyTorch is not installed")
class Matches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """A shift of the house player that lies in the checkout, as level.py would store it."""
        from phl_brains.ctu import openings
        from research.brain import house
        from research.brain.see import compact
        _, get = house.bundled(121)
        cls.play, tape = openings.schedule(["D01"], "5v5")[0], dict(get())
        T = len(tape["commands"])
        busy = np.zeros((T, 10), "i1")
        busy[100:112, 2], busy[200:212, 6] = 6, 2
        cls.want = house.sheet(tape, cls.play, tape["commands"], busy, 0, T)
        body, flag, hand = compact(tape["b"][:T])
        more = lambda a: np.concatenate([a[:T], a[T - 1:T]])
        rng = np.random.default_rng(0)
        other = rng.normal(0, .5, (T, 10, 8)).astype("f4")
        cls.q = dict(puck=more(tape["f"][:, 4:10].astype("f4")), body=more(body), flag=more(flag), hand=hand[0], roles=np.asarray(cls.play.roles, "i1"), aim=more(tape["extra"][:T, :, :2]),
                     commands=tape["commands"][:, :, :8] - other, other=other, busy=busy, who=np.zeros((T, 10), "i1"))

    def test_a_shift_of_a_match_reads_like_one_of_ours(self):
        from research.brain import matches
        got = matches.sheet(self.q)
        for k in ("puck", "body", "flag", "hand", "roles", "time", "remaining", "mask"):
            np.testing.assert_allclose(np.asarray(got[k], float), np.asarray(self.want[k], float), atol=1e-4, err_msg=k)
        np.testing.assert_allclose(got["controls"], self.want["controls"], atol=1e-4)
        self.assertGreater(np.abs(got["played"] - self.want["played"]).max(), .1)              # what was played is something else here

    def test_only_openings_that_everybody_learns_from(self):
        from research.brain import apprentice as a, matches
        self.assertEqual([matches.allowed(k) for k in ("5v5-G096-21247", "2v2-G001-5", "1v1-G104-9", "D01", "5v5-G085-1", "3v3-G089-1", "4v1-G113-7", "EXAM-H-3", "HANDS-12", None)],
                         [True, True, True, False, False, False, False, False, False, False])
        q = {k: v[:100] if v.ndim > 1 else v for k, v in self.q.items()} | dict(aim=self.q["aim"][:101], other=np.zeros((100, 10, 8), "f4"), roles=np.array([1, 1, 1, 1, 3] * 2, "i1"))
        q["commands"] = q["commands"].copy()
        q["commands"][60:72, 2, 7] = np.linspace(8, 96, 12)
        q["aim"] = q["aim"].copy()
        q["aim"][61:73, 2] = q["commands"][60:72, 2, 6:8]
        q["busy"], q["hit"] = np.zeros((100, 10), "i1"), np.zeros((100, 10), "f4")
        q["busy"][60:72, 2] = 6
        with tempfile.TemporaryDirectory() as d:
            packed = BytesIO()
            with ZipFile(packed, "w") as z:
                for n, start in enumerate(("5v5-G096-21247", "5v5-G086-300", "D01"), 1):
                    one = BytesIO()
                    np.savez_compressed(one, **q)
                    z.writestr(f"shifts/{n:04d}.npz", one.getvalue())
                    z.writestr(f"shifts/{n:04d}.json", json.dumps(dict(format=matches.FORMAT, start=start)))
            (Path(d) / "level-9.zip").write_bytes(packed.getvalue())
            packs = {"level-9.zip": (len(packed.getvalue()), sha256(packed.getvalue()).hexdigest())}
            shelf = a.Shelf({}, out=["loose", "roads"])
            self.assertEqual(matches.fill(shelf, d, False, packs), 3)
            self.assertEqual((shelf.names["advice"], [q[1:] for q in shelf.swings]), (["level-9-0001"], [(69, 0, 2, 6)]))
            self.assertEqual(shelf.batch("advice", 4, 48, swings=True).mask.shape, (48, 8, 4))
            with self.assertRaises(ValueError):                 # another file under this name
                matches.fill(shelf, d, False, {"level-9.zip": (packs["level-9.zip"][0], "0" * 64)})


if __name__ == "__main__":
    unittest.main()
