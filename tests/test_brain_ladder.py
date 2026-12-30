"""The ladder of men alone: the same starts for all, each player hears only what he would hear alone, and one rule that decides."""
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock
from zipfile import ZipFile

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
if np is not None:
    import research.teamplay as hook
    from phl_brains.ctu import skater
    from research import response
    from research.brain import bar, exam, fixed, ladder


class Mine:
    """A team policy of one seat: always forward, the stick to one side."""
    def reset(self):
        self.events = [dict(at=1)]

    def step(self, obs, roles):
        a = np.zeros((4, 8), "f4")
        a[0, 1], a[0, 6] = 1, 60
        return a


@unittest.skipUnless(np, "NumPy is not installed")
class LadderTests(unittest.TestCase):
    def test_every_pair_plays_the_same_starts_from_both_sides(self):
        plan = ladder.plan(16)
        self.assertEqual(len(plan), 112)
        for pair in ladder.PAIRS:
            each = {(number, side) for number in range(1, 17) for side in ((0,) if pair == "house-house" else (0, 1))}
            self.assertEqual({(n, s) for p, n, s in plan if p == pair}, each)
        self.assertEqual([p for p, *_ in plan[:4]], list(ladder.PAIRS))        # after four shifts everything has worked once

    def test_each_player_gives_the_orders_that_he_would_give_alone(self):
        from phl_brains.ctu.cli import entry
        *_, play = next(fixed.fixed("ladder"))
        self.assertFalse(hasattr(bar.link(), "reset"))                          # this tells a league player from a team policy
        rng = np.random.default_rng(0)
        for me, he in ((0, 5), (5, 0)):
            line = [None, None]
            line[me // 5], line[he // 5] = Mine(), bar.link()
            duel = ladder.Duel(play, 12, *line)
            team = hook.Shift(play, 12, *(p if isinstance(p, Mine) else None for p in line))
            guest = skater.Pair(play, [entry("house") if isinstance(p, Mine) else bar.link() for p in line], 12)
            self.assertEqual(np.flatnonzero(duel.mask).tolist(), [0, 5])
            for n in range(12):
                f, house = play.f[-1].copy(), np.zeros((10, 12), "f4")
                f[0], house[:, 1], house[:, 6] = n, 1, rng.uniform(-40, 40, 10)
                frame, wrists = SimpleNamespace(f=f, b=play.b[-1].copy()), {k: np.full((4, 3), float(k)) for k in (0, 4, 5, 9)}
                (out, paths), (a, _), (b, there) = duel.step(frame, house, wrists), team.step(frame, house, wrists), guest.apply(frame, house, wrists, n)
                np.testing.assert_array_equal(out[me], a[me])
                np.testing.assert_array_equal(out[he], b[he])
                rest = [k for k in range(10) if k not in (me, he)]
                np.testing.assert_array_equal(out[rest], house[rest])
                self.assertEqual(set(paths), {4, 9, he})
                np.testing.assert_array_equal(paths[he], there[he])
                np.testing.assert_array_equal(paths[4], wrists[4])

    def test_what_decides(self):
        def row(a, b, gf=0, ga=0):
            return dict(mine=dict(targets=a, gf=gf), theirs=dict(targets=b, gf=ga))
        self.assertEqual([ladder.ahead(r) for r in (row(2, 1), row(1, 0, 1), row(0, 0, 1), row(0, 0, 0, 1))], [1, 1, 1, -1])
        self.assertIn("BETTER", ladder.told([2, 1] * 5))
        self.assertIn("WORSE", ladder.told([-2, -1] * 5))
        self.assertIn("not known", ladder.told([1, -1] * 5))
        self.assertIn("too few", ladder.told([1]))

    def test_a_stop_the_table_and_the_zip(self):
        def shift(pair, number, weights):
            def one(where, opening, side, seconds, game=True):
                result = exam.rehearsal(where, opening, seconds)
                exam.write(where / "tries.json", "[]")
                exam.write(where / "score.json", result)
                return result
            return one
        a = SimpleNamespace(table=False, weights=None, starts=2, smoke=False, limit_minutes=None, seconds=1, no_game=True)
        with TemporaryDirectory() as box, mock.patch.object(ladder, "fetch"), mock.patch.object(ladder, "leg", shift), mock.patch("builtins.print") as said:
            out = Path(box) / "ladder-1"
            self.assertEqual(ladder.go(a, out), 0)
            self.assertIn("SUMMARY READY. The game, Read and Link work", [c.args[0] for c in said.call_args_list])
            with ZipFile(out / "ladder-1.zip") as z:
                names = z.namelist()
                self.assertEqual(len(names), 1 + 3 * 14)
                for name in names:                                              # a list of what may be in it
                    self.assertRegex(name, r"^(SUMMARY\.md|(read-house|link-house|read-link|house-house)/1v1-LADDER-1v1-G\d{3}-\d+-(red|blue)-1(-tries)?\.(json|npz))$")
                    self.assertNotIn(Path(box).name.encode(), z.read(name))
                self.assertIn("IN OUR POND", z.read("SUMMARY.md").decode())
            before = sorted(str(p) for p in out.rglob("tape.npz"))
            self.assertEqual(ladder.go(a, out), 0)
            self.assertEqual(sorted(str(p) for p in out.rglob("tape.npz")), before)
            next(out.glob("read-link/*.json")).unlink()                         # the plug was pulled before the mark: only this one again
            self.assertEqual(ladder.go(a, out), 0)
            self.assertEqual(len(list(out.rglob("tape.npz"))), len(before) + 1)
            with mock.patch.object(ladder, "code", lambda pair: "another player"):
                self.assertEqual(ladder.lines(out), ["Nothing is there yet"])

    def test_three_broken_shifts_stop_it(self):
        def broken(*_):
            return lambda *a: 1 / 0
        a = SimpleNamespace(table=False, weights=None, starts=2, smoke=False, limit_minutes=None, seconds=1, no_game=True)
        with TemporaryDirectory() as box, mock.patch.object(ladder, "fetch"), mock.patch.object(ladder, "leg", broken), mock.patch("builtins.print") as said:
            self.assertEqual(ladder.go(a, Path(box) / "x"), 1)
            self.assertTrue(any("IT DOES NOT WORK HERE" in str(c) for c in said.call_args_list))

    def test_a_wrong_file_is_loaded_again_and_never_used(self):
        good = ladder.sha256(b"good").hexdigest()
        with TemporaryDirectory() as box, mock.patch.object(ladder, "FILES", {"a.npz": ("t", good)}), mock.patch.object(ladder, "sleep"), \
                mock.patch.object(response, "verify"):
            path = Path(box) / "a.npz"
            path.write_bytes(b"bad")
            with mock.patch.object(ladder, "urlopen", side_effect=[OSError(), BytesIO(b"cut off"), BytesIO(b"good")]):
                ladder.fetch(box)
            self.assertEqual(path.read_bytes(), b"good")
            path.write_bytes(b"bad")
            with mock.patch.object(ladder, "urlopen", side_effect=lambda *_, **__: BytesIO(b"cut off")), self.assertRaises(SystemExit):
                ladder.fetch(box)

    def test_read_asks_for_no_other_file(self):
        names = {name: code for name, (_, code) in ladder.FILES.items()}
        with TemporaryDirectory() as box, mock.patch.object(response, "sha256", lambda data: SimpleNamespace(hexdigest=lambda: names[data.decode()])):
            for name in names:
                (Path(box) / name).write_bytes(name.encode())
            response.verify(box, release=True)                                  # what response.skater does for the variant read


if __name__ == "__main__":
    unittest.main()
