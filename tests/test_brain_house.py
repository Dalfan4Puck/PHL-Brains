import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


def weights():
    from phl_brains.ctu import assets
    try:
        return assets.weights(None)
    except Exception:
        return None


@unittest.skipUnless(torch, "PyTorch is not installed")
class HouseTest(unittest.TestCase):
    """The house player on tap: rows from the shared state, answers from tapes."""

    @classmethod
    def setUpClass(cls):
        from phl_brains.ctu.protocol import timing
        from research.brain import house
        from research.brain.see import compact
        facts, get = house.bundled(121)
        cls.facts, cls.tape = facts, get()
        cls.dt = np.array([.03, *(timing(k) / 100 for k in range(len(cls.tape["b"]) - 1))])
        cls.body, cls.flag, cls.hand = compact(cls.tape["b"])
        cls.puck = cls.tape["f"][:, 4:10]
        cls.rows, _ = house.rows(cls.puck, cls.body, cls.flag, cls.hand[0], facts["roles"], cls.dt)

    def test_rows_hold_what_the_house_player_reads(self):
        from phl_brains.ctu.geometry import blade, rot
        got, true, skaters = self.rows[1:], self.tape["b"][1:], [0, 1, 2, 3, 5, 6, 7, 8]
        for a, b in zip(blade(got), blade(true)):                       # the blade and its speed are exact
            self.assertLess(np.abs(a - b).max(), 2e-3)
        same = [0, 1, 2, 3, 4, 6, 11, 13, 17, 18, 19, 20, 21, 35, 36, 37]
        self.assertLess(np.abs(got[..., same] - true[..., same]).max(), 1e-3)
        angle = lambda i, e: np.degrees(np.arccos(np.clip((rot(got[:, skaters, i:i + 4], e) * rot(true[:, skaters, i:i + 4], e)).sum(-1), -1, 1)))
        self.assertLess(np.median(angle(25, [0, 0, 1.])), 1.5)          # the shaft of the stick
        self.assertLess(np.quantile(angle(25, [0, 0, 1.]), .9), 6)
        self.assertLess(np.median(angle(7, [0, 0, 1.])), 1)             # where he looks
        self.assertLess(np.median(np.abs(got[:, skaters, 15] - true[:, skaters, 15])), .05)

    def test_one_row_at_a_time_gives_the_same_rows(self):
        from research.brain import house
        first, before = house.rows(self.puck[:40], self.body[:40], self.flag[:40], self.hand[0], self.facts["roles"], self.dt[:40])
        for k in range(40, 60):
            b, before = house.rows(self.puck[k:k + 1], self.body[k:k + 1], self.flag[k:k + 1], self.hand[0], self.facts["roles"], self.dt[k], before)
            np.testing.assert_allclose(b[0], self.rows[k], atol=1e-4)

    def test_an_empty_slot_stays_empty(self):
        from research.brain import house
        roles = np.array([1, 0, 0, 0, 3, 1, 2, 0, 0, 3])
        b, _ = house.rows(self.puck[:5], self.body[:5], self.flag[:5], self.hand[0], roles, self.dt[:5])
        self.assertFalse(b[:, roles == 0].any())
        self.assertTrue(np.isfinite(b).all())

    def test_a_shift_without_a_known_start_gets_its_past_from_the_tape(self):
        from research.brain import house
        play, first = house.opening(self.tape, self.facts["roles"])
        self.assertEqual(first, 33)
        np.testing.assert_array_equal(play.b[-1], self.tape["b"][33])
        self.assertEqual(house.opening(self.tape, self.facts["roles"], "D01", "5v5")[1], 0)

    @unittest.skipUnless(torch and weights(), "The house weights are not installed")
    def test_the_answers_are_the_orders_he_gave(self):
        from phl_brains.ctu import house as original
        from research.brain import house
        team, n = original.load(), 45
        short = {k: v[:n + (k != "commands")] for k, v in self.tape.items()}
        play, first = house.opening(short, self.facts["roles"], "D01", "5v5")
        s = house.sheet(short, play, *house.answers(team, short, play, first), first, 900)
        self.assertEqual([s[k].shape for k in ("puck", "body", "flag", "controls", "mask", "played")],
                         [(n, 6), (n, 10, 13), (n, 10, 7), (n, 2, 4, 8), (n, 2, 4), (n, 2, 4, 8)])
        self.assertLess(np.abs(s["controls"] - s["played"]).max(), 1e-3)
        self.assertTrue(s["his"].all() and s["mask"].all())
        self.assertAlmostEqual(float(s["remaining"][0]), 30, places=4)
        # The same moments through the shared state: the same keys nearly always.
        tap = house.House(1)
        from research.brain.see import compact
        b = np.concatenate([play.b[:-1], short["b"][:n]])
        puck, (body, flag, hand) = np.concatenate([play.f[:-1, 4:10], short["f"][:n, 4:10]]), compact(b)
        aim = short["extra"][:, :, :2]
        out = [tap.begin(0, puck[:34], body[:34], flag[:34], hand[0], play.roles, aim[0])]
        out += [tap.step(0, puck[33 + k], body[33 + k], flag[33 + k], aim[k]) for k in range(1, n)]
        seats = [0, 1, 2, 3, 5, 6, 7, 8]
        same = np.array(out)[:, seats, :5] == short["commands"][:n, seats, :5]
        self.assertGreater(same.mean(), .95)

    def test_a_folder_of_shifts_is_read(self):
        from research.brain import house
        with tempfile.TemporaryDirectory() as d:
            leg = Path(d) / "4v1" / "leg-01"
            leg.mkdir(parents=True)
            np.savez(leg / "tape.npz", **self.tape)
            (leg / "score.json").write_text(json.dumps(self.facts), encoding="utf-8")
            broken = Path(d) / "4v1" / "leg-02"                 # a shift that broke off: a tape and no score
            broken.mkdir()
            (broken / "tape.npz").write_bytes(b"half")
            (Path(d) / "series.zip").write_bytes(b"half")
            (Path(d) / "series.json").write_text('{"legs": [{}]}', encoding="utf-8")
            (name, facts, get), = house.tapes(d)
            self.assertEqual((name, facts["start"]), ("4v1-leg-01", "D01"))
            np.testing.assert_array_equal(get()["b"], self.tape["b"])


if __name__ == "__main__":
    unittest.main()
