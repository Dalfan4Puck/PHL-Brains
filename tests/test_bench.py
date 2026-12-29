"""Recorded decisions and alignment of CTU wrist overrides."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples import bench


@unittest.skipIf(np is None, "Install NumPy")
class BenchTest(unittest.TestCase):
    def test_opening_packs(self):
        for pack, n, p, a in [("team-2v2-g", 249, 21, 2), ("s5-dev", 450, 53, 3)]:
            rows = list(bench.choices(pack))
            self.assertEqual(len(rows), n)
            self.assertEqual(len(set((r["leg"], r["actor"], r["command"]) for r in rows)), n)
            self.assertEqual(sum(r["action"] == "pass" for r in rows), p)
            self.assertEqual(sum(int(r["wrist_changed"]) for r in rows if r["action"] == "pass"), a)
            for row in rows:
                self.assertEqual(int(row["tick"]), round(int(row["command"]) * 10 / 3))
                self.assertEqual(bool(row["pass_value"]), int(row["receiver"]) >= 0)
                self.assertAlmostEqual(sum(float(row[f"p_{k}"]) for k in bench.MODES), 1, places=7)
                self.assertLessEqual(int(row["changed_commands"]), int(row["frames"]))

    def test_windows_and_axis_selection(self):
        # An override on the last substep of the fourth decision, in blue's entry.
        base = dict(
            coach=np.zeros((5, 2, 12)),
            wrist=np.zeros((17, 2, 4)),
            peak=np.zeros(2),
            red=np.empty((0, 36)),
            blue=np.zeros((1, 36)),
        )
        base["blue"][0, [0, 1, 2, 4, 24]] = [3, 5, 3, 6, 1]
        tape = dict(commands=np.zeros((5, 10, 12)), wrists=np.zeros((17, 10, 4)))
        tape["wrists"][12, 5, 0] = 1
        tape["commands"][3, 5, 6] = 0.1
        tape["commands"][4, 5, 0] = 1
        tape["wrists"][15, 0, 0] = 1
        leg = dict(start="D01", frames=5, physics=dict(ticks=17))
        row = next(bench.fields("s5-dev", 1, leg, base, tape))
        self.assertEqual(row["frames"], 2)
        self.assertEqual(row["tick"], 10)
        self.assertEqual(row["changed_commands"], 1)
        self.assertEqual(row["feet_changes"], 1)
        self.assertEqual(row["path_changes"], 1)
        self.assertEqual(row["aim_changes"], 1)
        self.assertEqual(row["following_changes"], 0)
        base["peak"][0] = 0.001
        with self.assertRaises(ValueError):
            bench.validate(base, leg)

    def test_refuse_mislabeled_calls(self):
        row = next(bench.choices("team-2v2-g"))
        self.assertEqual(bench.compare([row], [row]), 0)
        with self.assertRaises(ValueError):
            bench.compare([row], [dict(row, actor="9")])
        with self.assertRaises(ValueError):
            bench.compare([row], [dict(row, secure="nan")])
        with self.assertRaises(ValueError):
            bench.mode("unknown")
