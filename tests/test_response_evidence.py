"""Make it hard to claim an outcome before the player acted."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.response.sight import evidence as ev


def tape():
    return dict(
        b=np.zeros((4, 10, 48)),
        f=np.zeros((4, 12)),
        spin=np.zeros((4, 7)),
        extra=np.zeros((4, 10, 12)),
        commands=np.zeros((3, 10, 12)),
    )


class Evidence(unittest.TestCase):
    def test_count_only_the_players_own_commands(self):
        a, b = tape(), tape()
        b["commands"][0, 5, 0] = 1
        b["commands"][1, 0, 11] = 1
        self.assertIsNone(ev.first_difference(a, b, 0))
        self.assertEqual(ev.first_difference(a, b, 5), 0)
        b["commands"][2, 0, 7] = 5
        self.assertEqual(ev.first_difference(a, b, 0), 2)

    def test_same_name_different_start(self):
        for key in ("b", "f", "spin", "extra"):
            a, b = tape(), tape()
            b[key][0].flat[0] += 1
            with self.assertRaisesRegex(ValueError, "Starting values"):
                ev.first_difference(a, b, 0)

    def test_both_colours_or_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            key = "1v1-G055-33"
            (r / "other").mkdir()
            for side, seat in (("red", "focus"), ("blue", "other")):
                p = r / seat / key
                p.mkdir(parents=True)
                (p / "response.json").write_text(json.dumps(dict(side=side, opening=key)))
                if side == "red":
                    with self.assertRaisesRegex(ValueError, "both colours"):
                        ev.paths([r])
            self.assertEqual(set(ev.paths([r])), {(key, 0), (key, 5)})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                ev.paths([r, r])
            with self.assertRaisesRegex(ValueError, "Different schedules"):
                ev.compare(ev.paths([r]), {})

    def test_whole_games_stay_together(self):
        # Two opposite results from one game. Every resample must keep both.
        row = np.ones(len(ev.COLUMNS))
        data = {"1v1-G001-121": row, "1v1-G001-453": -row, "1v1-G002-73": row * 0}
        r = ev.summarize(data, 300)
        self.assertEqual((r["openings"], r["games"], r["shiftsPerPlayer"]), (3, 2, 6))
        for v in r["changePerShift"].values():
            self.assertEqual(
                [v[k] for k in ("low", "high", "mean", "up", "same", "down")], [0, 0, 0, 1, 1, 1]
            )
