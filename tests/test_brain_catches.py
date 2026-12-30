"""catches.py: a puck that was won and kept is a lesson, with the orders that were really played."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


def shift(T=120):
    """A shift of level.py with three pucks that somebody gets: red's third man at 40 (Link since 30, he keeps it for 25 decisions), blue's first man at 80 (the house
    player, 25), red's third man again at 107 (Link, the shift ends too soon)."""
    q = dict(puck=np.zeros((T + 1, 6), "f4"), body=np.zeros((T + 1, 10, 13), "f4"), flag=np.zeros((T + 1, 10, 7), "i1"), hand=np.ones(10, "f4"), roles=np.array([1, 1, 1, 1, 3] * 2, "i1"),
             aim=np.zeros((T + 1, 10, 2), "f4"), commands=np.zeros((T, 10, 8), "f4"), other=np.zeros((T, 10, 8), "f4"), busy=np.zeros((T, 10), "i1"),
             who=np.zeros((T, 10), "i1"), hit=np.zeros((T, 10), "f4"))
    q["commands"][..., 5:] = np.random.default_rng(0).normal(0, 9, (T, 10, 3))
    q["body"][..., 7] = 50
    for a, b, i in ((40, 65, 2), (80, 105, 5), (107, T + 1, 2)):
        q["body"][a:b, i, 7] = .2
        q["hit"][a - 1, i] = .01
    q["who"][30:50, 2] = q["who"][100:, 2] = 1
    q["other"][30:50, 2, 5:] = 7                                    # the house player would have done something else
    return q


@unittest.skipUnless(torch, "PyTorch is not installed")
class Catches(unittest.TestCase):
    def test_only_a_puck_that_he_won_with_a_blow_and_kept(self):
        from research.brain import catches
        q = shift()
        found = lambda: catches.find(q["puck"], q["body"], q["flag"], q["roles"], q["hit"])
        self.assertEqual(found(), [(39, 2, 25), (79, 5, 25), (106, 2, 14)])
        self.assertEqual(catches.whole(q), [(39, 0, 2, 30, 57), (106, 0, 2, 100, 107)])        # Link's, from his first order in this seat. The second ends with the blow
        q["who"][:50, 2] = 2
        with patch.object(catches, "WAY", 29):
            self.assertEqual(catches.whole(q)[0], (39, 0, 2, 10, 57))           # Pickup's, not more than so long before the blow
        q["body"][50, 2, 7] = 50                                                # it leaves him after ten decisions
        self.assertEqual((found()[0], catches.whole(q)[0]), ((39, 2, 10), (39, 0, 2, 0, 40)))
        q["body"][50, 2, 7], q["hit"][39] = .2, 0                               # nobody touched it
        self.assertEqual(found(), [(79, 5, 25), (106, 2, 14)])

    def pack(self, d, many=2):
        """A small archive of such shifts, and what matches.py has to know about it."""
        from research.brain import matches
        packed = BytesIO()
        with ZipFile(packed, "w") as z:
            for n in range(1, many + 1):
                one = BytesIO()
                np.savez_compressed(one, **shift())
                z.writestr(f"shifts/{n:04d}.npz", one.getvalue())
                z.writestr(f"shifts/{n:04d}.json", json.dumps(dict(format=matches.FORMAT, start=f"4v4-G09{n}-300")))
        (Path(d) / "level-9.zip").write_bytes(packed.getvalue())
        return {"level-9.zip": (len(packed.getvalue()), sha256(packed.getvalue()).hexdigest())}

    def test_the_words_are_the_orders_that_were_played(self):
        from research.brain import apprentice as a, matches, net
        with tempfile.TemporaryDirectory() as d:
            shelf = a.Shelf({}, out=["loose", "roads"])
            matches.fill(shelf, d, False, self.pack(d, 1))
        self.assertEqual((shelf.catches, shelf.asks), ([(0, 39, 0, 2, 30, 57), (0, 106, 0, 2, 100, 107)], []))
        s, q = shelf.parts["advice"][0], shift()
        np.testing.assert_array_equal(s["controls"][30:57, 0, 2], q["commands"][30:57, 2])
        x = shelf.batch("advice", 64, 48, mirror=0, catches=shelf.catches[:1])
        words = x.heavy > 1
        self.assertEqual((words[:, 1::2].any().item(), words[..., [0, 1, 3]].any().item()), (False, False))              # only his words count more
        many = words[:, ::2, 2].sum(0)
        self.assertEqual((int(many.min()), int(many.max())), (27, 27))          # from his first order to 18 decisions after the blow. A short way is whole in every window
        self.assertTrue(x.mask[words].all())
        first = words[:, ::2, 2].float().argmax(0)
        self.assertGreater(len(set(first.tolist())), 10)                        # not always at the same place
        want = net.encode(torch.from_numpy(q["commands"][30:57, 2]))
        for line in (0, 5, 9):
            np.testing.assert_array_equal(x.tokens[int(first[line]):int(first[line]) + 27, 2 * line, 2], want)

    def test_the_windows_of_a_long_way(self):
        """Half of them hold the blow and what comes after it. The others lie anywhere on the way, and all have words in them."""
        from research.brain import catches
        rng = np.random.default_rng(0)
        at, first, end, T = 300, 210, 318, 48
        t = np.array([catches.start(at, first, end, T, 800, rng) for _ in range(2000)])
        self.assertTrue(((t + T > first) & (t < end)).all())
        whole = (t + T >= end) & (t <= at - 12)
        self.assertAlmostEqual(whole.mean(), .5, delta=.05)
        self.assertLess(t.min(), first)
        self.assertEqual(int(np.clip(t, at - 30, at - 12)[whole].min()), at - 30)
        self.assertTrue(all(0 <= catches.start(5, 0, 6, T, 20, rng) <= 20 for _ in range(50)))              # at the begin of a shift

    def test_the_learner_reads_them_and_is_asked_about_others(self):
        from research.brain import apprentice as a, catches, matches, net
        from tests.test_brain_swing import TheSwing
        TheSwing.setUpClass()
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, redirect_stdout(StringIO()):
                (Path(d) / "night" / "brain").mkdir(parents=True)
                net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(d) / "night" / "brain" / "brain.npz")
                line = ["--part", "learn", "--folder", str(Path(d) / "night-2"), "--tonight", str(Path(d) / "night"), "--pond", "--lessons", TheSwing.box.name, "--device", "cpu", "--windows", "2",
                        "--length", "48", "--every", "4", "--minutes", ".2", "--warm", "0", "--catches", "6", "--more", d]
                with patch.object(matches, "PACKS", self.pack(d)), patch.object(catches, "CHECK", 2):
                    self.assertEqual(a.main(line), 0)
                now = json.loads(torch.load(Path(d) / "night-2" / "brain" / "state.pt", weights_only=True)["now"])
                told = json.loads((Path(d) / "night-2" / "others.json").read_text())["line"]
        finally:
            TheSwing.doClassCleanups()
        self.assertRegex(told, r"\. way to the puck: \d+\.\d{3} away from the orders on 2 whole ways that he has never read, lower is closer\. He learns from 2 others, each read \d+ times")
        self.assertEqual(now["caught"], 2 * now["lessons"]["catches"])
        self.assertAlmostEqual(now["lessons"]["catches"], now["step"] / 6, delta=2)


if __name__ == "__main__":
    unittest.main()
