import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import rally, rounds, roundfilm, repeatround


def stage():
    frame = SimpleNamespace(f=np.zeros(12), b=np.zeros((10, 48)), spin=np.zeros(7))
    return SimpleNamespace(commands=np.zeros((10, 10, 12)), raw=np.zeros((10, 3, 623)), frames=[frame])


class CompleteShift(unittest.TestCase):
    @staticmethod
    def blocked(code):
        error = PermissionError()
        error.winerror = code
        return error

    @patch.object(rounds, "sleep")
    def test_publish_retries_a_busy_directory(self, pause):
        draft, target = Mock(), Mock()
        target.exists.return_value = False
        draft.rename.side_effect = [self.blocked(5), self.blocked(32), None]
        rounds.publish(draft, target)
        self.assertEqual(draft.rename.call_count, 3)
        self.assertEqual(pause.call_count, 2)
        self.assertEqual(target.exists.call_count, 3)

    @patch.object(rounds, "sleep")
    def test_never_replaces_a_result_or_hides_a_permanent_error(self, pause):
        draft, target = Mock(), Mock()
        target.exists.side_effect = [False, True]
        draft.rename.side_effect = self.blocked(32)
        with self.assertRaises(FileExistsError):
            rounds.publish(draft, target)
        draft.rename.assert_called_once_with(target)
        target.exists.side_effect = None
        target.exists.return_value = False
        draft.rename.side_effect = self.blocked(13)
        with self.assertRaises(PermissionError):
            rounds.publish(draft, target)
        self.assertEqual(pause.call_count, 1)
        draft.rename.side_effect = self.blocked(32)
        with self.assertRaises(PermissionError):
            rounds.publish(draft, target)
        self.assertEqual(pause.call_count, 8)


class ColdReferences(unittest.TestCase):
    def test_shared_rink_and_opponent(self):
        a = dict(host="cold", seed=4, count=3, seat="defender", inputs=list("abcdXYef"), models=3)
        b = dict(a, inputs=list("abcdZef"), models=2, parts=5)
        self.assertEqual(repeatround.schedule(a), repeatround.schedule(b))
        for changed in [
            dict(inputs=list("abcqZef")),
            dict(inputs=list("abcdZeg")),
            dict(seat="carrier"),
        ]:
            self.assertNotEqual(repeatround.schedule(a), repeatround.schedule(dict(b, **changed)))
        with self.assertRaises(ValueError):
            repeatround.schedule(dict(a, host="reused"))

    def test_unchanged_score_is_not_a_repeat(self):
        from copy import deepcopy

        a = dict(
            key="0001-red", source=[21, 12], rows=[dict(meta={"seed": 3}, initial="A", outcome=111)]
        )
        tape = dict(
            track=[[17]],
            lengths=[1],
            goal=False,
            rows={str(k): dict(cmd=[[0]], hold=[k], hits=[]) for k in (0, 1)},
        )
        self.assertTrue(repeatround.same(a, a, tape, tape))
        b = deepcopy(a)
        b["rows"][0]["initial"] = "B"
        self.assertFalse(repeatround.same(a, b, tape, tape))
        self.assertFalse(repeatround.same(a, a, tape, dict(tape, track=[[16]])))
        u = deepcopy(tape)
        u["rows"]["1"]["cmd"][0][0] = 1
        self.assertFalse(repeatround.same(a, a, tape, u))
        with self.assertRaises(ValueError):
            repeatround.same(a, dict(a, source=[28, 12]), tape, tape)


class PairedPlays(unittest.TestCase):
    def test_timing_of_change(self):
        a, b = stage(), stage()
        b.commands[5, 0, 0] = 1
        self.assertEqual(rounds.check(a, b, 0), dict(decision=5, change=True, initial=True, early=False))
        self.assertTrue(rounds.check(a, b, 1)["early"])
        b.raw[5, 1, 4] = 3
        self.assertFalse(rounds.check(a, b, 0)["early"])
        b.raw[3, 2, 4] = 0.01
        self.assertTrue(rounds.check(a, b, 0)["early"])

    def test_first_intervention_and_repeat_drift(self):
        read = np.zeros((10, 97))
        read[5:9, 93] = 1
        read[6:8, 96] = 1
        flag = dict(decision=5, change=True, early=False)
        movement = rounds.decisions(read, flag)
        self.assertTrue(flag["early"])
        self.assertEqual(movement, dict(first=6, adjusted=2, lateral=4, drive=0, wrist=0))
        flag.update(decision=6, early=False)
        rounds.decisions(read, flag)
        self.assertFalse(flag["early"])

    def test_a_reader_choice_can_precede_a_later_changed_input(self):
        read = np.zeros((12, 101))
        read[5:, 100] = 1
        flag = dict(decision=7, change=True, early=False)
        result = rounds.decisions(read, flag)
        self.assertFalse(flag["early"])
        self.assertEqual(result["alternative"], 7)
        self.assertEqual(result["adjusted"], 0)
        flag["decision"] = 4
        rounds.decisions(read, flag)
        self.assertTrue(flag["early"])
        read = np.zeros((12, 93))
        read[2:6, 89] = 5
        read[4:6, 92] = 1
        flag["early"] = False
        self.assertEqual(rounds.decisions(read, flag)["wrist"], 4)
        self.assertFalse(flag["early"])

    def test_complete_colours(self):
        data = {
            k: [dict(key=k, meta=dict(index=0, carrier=i, players=["a", "b"]))]
            for i, k in ((0, "0000-red"), (5, "0000-blue"))
        }
        starts = {k: [7, 501] for k in data}
        rounds.matched(dict(count=1), data, starts, False)
        starts["0000-red"] = [7, 550]
        with self.assertRaises(ValueError):
            rounds.matched(dict(count=1), data, starts, False)
        starts = {k: [1, 501] for k in data}
        with self.assertRaises(ValueError):
            rounds.matched(dict(count=1), data, starts, False)

    def test_combined_colour_uncertainty(self):
        starts = {"0000-red": [7, 101], "0000-blue": [7, 101]}
        a = dict(outcome=0)
        rows = {"0000-red": [a, dict(outcome=-50)], "0000-blue": [a, dict(outcome=70)]}
        q = rounds.interval(rows, starts, 1)
        self.assertEqual(q["games"], 1)
        self.assertEqual(q["interval"], [10.0, 10.0])

    def test_optional_practice_tape(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        st = stage()
        st.op = SimpleNamespace(focus=5, roles=np.zeros(10))
        players = [SimpleNamespace(spar=None), SimpleNamespace(spar=SimpleNamespace(log=[(3,), (8,)]))]
        a = (
            st,
            [np.zeros((10, 45)), np.zeros((10, 97))],
            [0, 1, 0, 1, 1, 444],
            players,
            np.ones((2, 14)),
        )
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.npz"
            with self.assertRaises(ValueError):
                rally.record(p, *a, (7, 80))
            rally.record(p, *a, (2, 80))
            with np.load(p, allow_pickle=False) as f:
                self.assertEqual(f["read_1"].shape, (10, 97))
                np.testing.assert_array_equal(f["decision_1"], [3, 8])
                self.assertEqual(f["decision_0"].size, 0)
                self.assertEqual(f["ticks"].shape, (30, 623))
            with self.assertRaises(FileExistsError):
                rally.record(p, *a, (2, 80))

    def test_label_defending_colour(self):
        shots = [
            dict(
                key="0000-blue",
                move=45,
                first=4,
                rows=[
                    dict(defender=dict(control=80, attackingTime=180)),
                    dict(defender=dict(control=100, attackingTime=155)),
                ],
            )
        ]
        a = roundfilm.points("defender", shots)
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]["title"], "Red · margin +0.45 s")
        self.assertEqual(a[0]["jump"], 0)
