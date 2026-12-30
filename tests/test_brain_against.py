"""Our team against the bar, face to face: the fair list, whose orders reach whom, the rule and the long list of goals."""
from collections import Counter
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock
import unittest
import zipfile

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
if np is not None:
    from research.brain import against, bar


class Loud:
    """A team policy that gives an order in every seat, also in seats without a man."""
    def __init__(self):
        self.dice = np.random.default_rng(1)

    def reset(self):
        pass

    def step(self, obs, roles):
        a = self.dice.uniform(-1, 1, (4, 8)).astype("f4")
        a[:, 6:] *= 60
        return a


def mark(number, on=0, danger=0., puck=0., lineup="3v3", side=0, goals=0):
    end = lambda k: dict(targets=on * k, danger=danger * k, controlTicks=100 * puck * k, gf=goals * k, ga=0, shots=on * k, transfers=0, jam=0.)
    return dict(start=f"EXAM-H-{lineup}-G{60 + number % 40:03d}-{number}", lineup=lineup, side=side, mine=end(1), theirs=end(0), frames=900, seconds=30, game=True, who="Read x against y")


@unittest.skipUnless(np, "NumPy is not installed")
class AgainstTests(unittest.TestCase):
    def test_every_twenty_shifts_are_fair(self):
        plan = against.starts(200)
        self.assertEqual([n for n, *_ in plan], list(range(1, 201)))
        for k in range(0, 200, 20):
            some = Counter((line, side) for _, line, side, _ in plan[k:k + 20])
            for line in {line for line, _ in some}:
                if line in ("1v1", "2v2", "3v3", "5v5"):
                    self.assertEqual(some[line, 0] + some[line, 1], 2)
                else:
                    self.assertEqual((some[line, 0], some[line, 1]), (1, 1), (k, line))
        for a, b in zip(plan[:100], plan[100:]):
            self.assertEqual((a[1], 1 - a[2], a[3].id), (b[1], b[2], b[3].id))

    def test_no_order_of_ours_reaches_their_side(self):
        """In every line-up and from both sides: their five seats get what bar.py gives them, whatever our team orders."""
        from research.teamplay import play as stage
        first, dice, before = {}, np.random.default_rng(0), stage.Shift
        for _, line, side, opening in against.starts(200):
            first.setdefault((line, side), opening)
        self.assertEqual(len(first), 20)
        for (line, side), opening in first.items():
            hooks, other = [], 1 - side

            def leg(where, opening, side, seconds, game, seed):
                hooks.append(stage.Shift(opening, 6, *((None, Loud()) if side else (Loud(), None))))
                return {}
            with mock.patch.object(against, "untouched"):
                against.facing(leg)(None, opening, side, 1, False, 0)
            lone = against.alone(opening, other)
            self.assertEqual(lone, line[2 * (1 - side)] == "1")
            theirs = bar.Solo(opening, 6, *[bar.link() if lone and k == other else None for k in (0, 1)])
            men = [5 * side + k for k in range(4) if opening.roles[5 * side + k] > 0]
            self.assertEqual(np.flatnonzero(hooks[0].mask).tolist(), sorted(men + [5 * other] * lone))
            for n in range(6):
                f, house = opening.f[-1].copy(), np.zeros((10, 12), "f4")
                f[0], house[:, 1], house[:, 6] = n, 1, dice.uniform(-40, 40, 10)
                frame, wrists = SimpleNamespace(f=f, b=opening.b[-1].copy()), {k: np.full((4, 3), float(k)) for k in np.flatnonzero(opening.roles)}
                (out, paths), (want, there) = hooks[0].step(frame, house, wrists), theirs.step(frame, house, wrists)
                seats = slice(5 * other, 5 * other + 5)
                np.testing.assert_array_equal(out[seats], want[seats], f"{line} {side}")
                self.assertTrue(np.abs(out[men] - house[men]).max() > 0)
                self.assertEqual({k for k in paths if k // 5 == other}, {k for k in there if k // 5 == other})
                for k in paths:
                    if k // 5 == other:
                        np.testing.assert_array_equal(paths[k], there[k])
        self.assertIs(stage.Shift, before)

    def test_a_shift_in_which_their_seats_got_other_orders_does_not_count(self):
        opening = lambda blue: SimpleNamespace(roles=np.array([1, 1, 0, 0, 3] + [1] * blue + [0] * (4 - blue) + [3]))
        with TemporaryDirectory() as box:
            box = Path(box)

            def told(men, seat):
                his, sent = np.zeros((50, 10, 12), "f4"), np.zeros((50, 10, 12), "f4")
                sent[:, seat, 1] = 1
                np.savez(box / "house.npz", orders=his)
                np.savez(box / "tape.npz", commands=sent)
                against.untouched(box, opening(men), 1)
            told(2, 0)                                  # our own seat
            told(1, 5)                                  # Link
            for seat in (5, 6):
                with self.assertRaises(ValueError):
                    told(2, seat)

    def test_the_rule(self):
        word = lambda **how: against.verdict([mark(n, **{k: v(n) for k, v in how.items()}) for n in range(1, 81)])
        noise = lambda n: (-1) ** (n // 2)
        self.assertEqual(word(on=lambda n: n % 3 == 0, danger=lambda n: -1.)[0], 1)                    # shots on target come first
        self.assertEqual(word(on=lambda n: -(n % 3 == 0), danger=lambda n: 1.)[0], -1)
        ahead = word(on=noise, danger=lambda n: .1 + .1 * noise(n), puck=lambda n: -5.)
        self.assertEqual(ahead[0], 1)
        self.assertIn("AHEAD, by danger", ahead[1])
        only = word(on=noise, danger=noise, puck=lambda n: 5. + noise(n))
        self.assertEqual(only[0], 0)                                                                 # the puck alone is no win
        self.assertIn("LEVEL in shots, ahead with the puck. That is no win", only[1])
        self.assertEqual(word(on=noise, danger=noise, puck=noise)[1][-5:], "LEVEL")
        self.assertIsNone(against.verdict([mark(n, on=1) for n in range(59)])[0])
        self.assertTrue(against.verdict([mark(n, on=1) for n in range(79)])[1].startswith("60 shifts"))   # whole twenties
        self.assertEqual(against.verdict([mark(n, goals=1) for n in range(60)])[0], 1)                # a goal without a counted shot is one on target

    def test_the_long_list_of_goals(self):
        with TemporaryDirectory() as box:
            path = Path(box) / "goals.csv"
            rows = [mark(1, goals=1), mark(2, goals=1, lineup="4v1", side=1), mark(3, on=2, lineup="4v3")]
            self.assertEqual(against.add("night-a", rows, path=path), 3)
            self.assertEqual(against.add("night-a", rows, path=path), 0)                              # nothing counts twice
            self.assertEqual(against.add("night-b", rows[:1] + [mark(4) | dict(game=False)], path=path), 1)     # and our pond not at all
            self.assertEqual(against.score(path)[1].split()[-5:], ["4", "3-0", "2-0", "0-0", "1-0"])

    @unittest.skipUnless(find_spec("torch"), "needs PyTorch, see research/brain/README.md")
    def test_a_few_shifts_in_the_pond(self):
        from research.brain import hands, net
        with TemporaryDirectory(ignore_cleanup_errors=True) as box:
            box, said = Path(box), StringIO()
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), box / "new-brain.npz")
            name, leg = hands.ours(box / "new-brain.npz")
            who = f"{name} against the bar", against.facing(leg)
            some = [s for s in against.starts() if s[1] in ("4v1", "2v2")][:3]
            with mock.patch.object(against, "starts", lambda n=100: [(k + 1, *s[1:]) for k, s in enumerate(some)]):
                with redirect_stdout(said):
                    self.assertEqual(against.go(box / "face", who, 3, seconds=1, game=False), 0)
                    self.assertEqual(against.go(box / "face", who, 3, seconds=1, game=False), 0)
            text = said.getvalue()
            self.assertIn("SUMMARY READY", text)
            self.assertIn("IN OUR POND AND NOT IN THE GAME", text)
            self.assertEqual(text.count("played in"), 3)                                              # the same line again plays nothing
            with zipfile.ZipFile(box / "face/face.zip") as z:
                self.assertEqual(sorted(z.namelist()), sorted(["table.txt"] + [f"d/00{k}.{end}" for k in (1, 2, 3) for end in ("json", "npz")]))


if __name__ == "__main__":
    unittest.main()
