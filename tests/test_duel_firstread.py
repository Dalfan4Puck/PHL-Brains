"""Check the boundary between the tap and the next observation."""

import unittest
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from research.duel import firstread
from phl_brains.ctu.protocol import timing


class FirstRead(unittest.TestCase):
    def setUp(self):
        self.a = np.tile([0, 1, 0, 1, 0], (15, 1))
        self.b = np.tile([0, 0, 1, 1, 1], (15, 1))
        self.n = sum(timing(i) for i in range(len(self.a)))
        self.hit = dict(tick=10, beaten=True, held=False)
        self.owner = np.r_[np.zeros(10, int), np.full(self.n - 10, 5, int)]

    def rows(self):
        return list(
            firstread.views(self.owner, 5, self.hit, firstread.read_pair(self.a, self.b, self.n))
        )

    def test_skip_command_which_caused_the_hit(self):
        # Three decisions cover exactly ten ticks. Tick ten belongs to command three.
        self.a[:4, :3] = [0, 0, 1]
        self.b[:4, :3] = [0, 1, 0]
        row = self.rows()[0]
        self.assertEqual(row["bothRight"], 1)
        self.assertEqual(row["delay"], timing(3))
        self.assertEqual(row["tick"], 9 + timing(3))
        self.assertEqual(row["carrierPress"], 1)
        self.assertEqual(row["checkerPress"], 0)
        self.assertEqual(row["held"], 0)

    def test_initial_loose_then_gain_and_return(self):
        self.owner[10:18] = -1
        self.owner[29:] = 0
        rows = self.rows()
        self.assertEqual([u["truth"] for u in rows], ["loose", "checker", "carrier"])
        self.assertEqual(firstread.count(rows), [3, 1, 1, 3, 1, 0, 3])

    def test_colour_and_checker_are_independent(self):
        for side in (0, 5):
            for label in firstread.ROLES:
                with TemporaryDirectory() as temp:
                    folder = Path(temp)
                    meta = dict(carrier=side)
                    seat = int(side != 5 * firstread.ROLES.index(label))
                    (folder / "duel.json").write_text(json.dumps(meta))
                    np.savez(
                        folder / "views.npz",
                        **{"read_" + str(seat): self.a, "read_" + str(1 - seat): self.b},
                    )
                    r = dict(meta=meta, ticks=self.n, events={})
                    for who in firstread.ROLES:
                        current = who == label
                        r[who] = dict(control=self.n - 10 if current else 10)
                        r["events"][who] = dict(
                            hits=[self.hit] if current else [],
                            control=[[10, self.n]] if current else [[0, 10]],
                        )
                    self.assertEqual(list(firstread.shift(folder, r, label)), self.rows())

    def test_require_real_loss_and_aligned_logs(self):
        self.owner[14] = 0
        with self.assertRaises(ValueError):
            self.rows()
        for a, b in ((self.a, self.b[:-1]), (self.a[1:], self.b[1:]), (self.a * 2, self.b)):
            with self.assertRaises(ValueError):
                firstread.read_pair(a, b, self.n)
