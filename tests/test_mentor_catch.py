"""Tests of the timing of an independent follow-up contact."""

import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Hockey measurements need NumPy") from exc

from research.mentor.catch import fresh, contrast, METRICS


class Follow(unittest.TestCase):
    def test_returns_after_baseline_measurement(self):
        hit = np.zeros(50, bool)
        other = np.zeros(50, bool)
        hit[0] = True
        hit[5] = True
        self.assertFalse(fresh(hit, other))
        hit[6] = True
        self.assertFalse(fresh(hit, other))
        hit[10] = True
        self.assertTrue(fresh(hit, other))
        for k in [2, 10]:
            other[k] = True
            self.assertFalse(fresh(hit, other))
            other[k] = False
        other[11] = True
        self.assertTrue(fresh(hit, other))

    def test_grounded_pair_counts(self):
        def row(first, x, win):
            return dict.fromkeys(METRICS, x) | dict(status="ok", held=win, first=first)

        data = {
            "1v1-G063-123:blue": {
                "a": row(7, 2, True),
                "b": row(17, 2, False),
                "c": row(18, 7, False),
                "d": {"status": "late"},
            }
        }
        a = contrast(data, "held")
        self.assertEqual(a["pairs"], 2)
        self.assertEqual(a["values"]["relative"], [0.75] * 3)
        z = contrast(data, "held", True)
        self.assertEqual(z["pairs"], 1)
        self.assertEqual(z["values"]["relative"], [0.5] * 3)


class Screen(unittest.TestCase):
    def test_both_skaters_up_to_first_changed_request(self):
        from research.mentor.practice import pair

        x = np.zeros((6, 2, 152), "f")
        y = np.zeros((6, 2, 8), "f")
        a = x.copy()
        b = y.copy()
        b[3, 0, 6] = 0.02
        a[4, 1, 5] = 0.05
        left = ({}, x, y)
        right = ({}, a, b)
        z = pair(left, right)
        self.assertEqual(z["firstChangedDecision"], 3)
        self.assertTrue(z["sameObservations"])
        self.assertTrue(z["firstChangeGuestOnly"])
        a[3, 1, 1] = 0.00002
        self.assertFalse(pair(left, right)["sameObservations"])
        a[0, 0, 5] = 0.00001
        self.assertFalse(pair(left, right)["startSame"])
        b[1, 1, 0] = 1
        self.assertFalse(pair(left, right)["firstChangeGuestOnly"])

    def test_short_taps_and_early_misses_are_retained(self):
        from research.mentor.practice import count

        q = np.zeros((100, 5), bool)
        self.assertEqual(count(q)["hit"], 0)
        q[:, 0] = True
        q[0, 1] = q[0, 3] = q[22, 1] = q[22, 4] = True
        r = count(q)
        self.assertEqual((r["firstBack"], r["full"], r["retouchClear"]), (1, 1, 1))


class Observation(unittest.TestCase):
    def test_five_samples_and_future_do_not_overlap(self):
        from research.mentor.separation import classify, next_pulse

        own = np.ones(60, bool)
        self.assertEqual(classify(own, None, 50), "no_hit")
        self.assertEqual(classify(own, 4, 50), "no_pre")
        self.assertEqual(classify(own, 6, 50), "short_future")
        own[10] = False
        self.assertEqual(classify(own, 5, 50), "eligible")
        own[9] = False
        self.assertEqual(classify(own, 5, 50), "lost_early")
        self.assertEqual(classify(own, 6, 50), "lost_early")
        self.assertEqual(classify(own, 58, 50), "short_observation")
        pulse = np.zeros(61, bool)
        pulse[5] = pulse[60] = True
        self.assertFalse(next_pulse(pulse, 5))
        pulse[59] = True
        self.assertTrue(next_pulse(pulse, 5))
        pulse[:] = False
        pulse[5] = pulse[10] = True
        self.assertTrue(next_pulse(pulse, 5))

    def test_first_loss_recovery_requires_clear_retouch(self):
        from research.mentor.separation import immediate

        own = np.ones(100, bool)
        own[41] = False
        tap = np.zeros(100, bool)
        blocked = np.zeros(100, bool)
        self.assertIsNone(immediate(own, tap, blocked, 41))
        tap[42] = True
        self.assertEqual(immediate(own, tap, blocked, 41), {"ticks": 1, "next": 42, "end": 100})
        for j in [41, 42]:
            blocked[j] = True
            self.assertIsNone(immediate(own, tap, blocked, 41))
            blocked[j] = False
        own[41:52] = False
        tap[52] = True
        self.assertIsNone(immediate(own, tap, blocked, 41))
        self.assertIsNone(immediate(own, tap, blocked, 100))

    def test_shared_endpoints_and_ties(self):
        from research.mentor.separation import FIELDS, shared, same_start

        def sample(h, y):
            return {
                "1v1-G078-12570:red": dict(
                    H=h, after=dict.fromkeys(FIELDS, 3), still50=y, n50="eligible", n100="short_future"
                )
            }

        data = {"a": sample(61, True), "b": sample(61, False), "c": sample(72, False)}
        self.assertEqual(same_start(data, "still50")["pairs"], 2)
        self.assertEqual(same_start(data, "pulse")["pairs"], 0)
        z = same_start(data, "still50", 10)
        self.assertEqual(z["pairs"], 1)
        self.assertEqual(z["correct"]["radial"], 0.5)
        first = next(shared(data))
        self.assertEqual(first["survive50"], 1)
        self.assertIsNone(first["survive100"])
        self.assertEqual(first["postOpenIce"], 3)

    def test_radial_and_absolute(self):
        from research.mentor.separation import features

        points = np.array([[1.0, 0.0, 0.0]] * 5)
        points[4] = [1.0, 1.0, 0.0]
        m = features(points)
        self.assertEqual(m["radial"], 0)
        self.assertEqual(m["openIce"], 0)
        self.assertAlmostEqual(m["open3d"], (np.sqrt(2.0) - 1) * 25)
        points[4] = [0.96, 0.0, 0.0]
        self.assertAlmostEqual(features(points)["radial"], -1.0)

    def test_no_comparison_with_same_game(self):
        from research.mentor.separation import FIELDS, matrix

        rows = {}
        for game, side, win, d in [
            ("G060", "red", True, 1.0),
            ("G060", "blue", False, 0.0),
            ("G061", "blue", False, 1.0),
        ]:
            rows[f"1v1-{game}-87:{side}"] = dict(still50=win, after=dict.fromkeys(FIELDS, d))
        a = matrix(rows, {"G060": 0, "G061": 1}, "still50")
        self.assertEqual(a[:, :, 0].sum(), 1)
        self.assertEqual(a[0, 1, 1], 0.5)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is needed to edit a neural wrist")
class Readout(unittest.TestCase):
    def test_change_is_bounded(self):
        from research.mentor.readout import solve

        z = solve(np.eye(5), np.eye(5), np.ones((5, 2)) * 100)
        self.assertTrue(np.allclose(np.linalg.norm(z, axis=0), [0.022, 0.022]))
        self.assertFalse(solve(np.eye(5), np.eye(5), np.zeros((5, 2))).any())

    def test_training_inputs_exclude_other_games_and_pinned_holds(self):
        from research.mentor.readout import targets

        o = np.zeros((60, 152), "f")
        o[:, 10] = 1
        q = dict(
            obs=o,
            coord=np.array([[1, 50, 0], [8, 150, 0], [2, 100, 5]]),
            ctrl=np.zeros((60, 3, 8), "f"),
            tcuts=np.array([0, 67, 134, 201]),
            cuts=np.array([0, 20, 40, 60]),
            trace=np.zeros((201, 5), bool),
        )
        for j in [0, 67, 134]:
            q["trace"][j + 10 : j + 60, 0] = True
            q["trace"][j + 10 : j + 13, 1] = True
        q["trace"][144:194, 1] = True
        q["ctrl"][:20, 2, 6] = np.arange(20)
        q["ctrl"][20:40, 2, 6] = 72
        y, w = targets(q)
        self.assertGreater(w[:20].sum(), 0)
        self.assertFalse(w[20:].any())
        self.assertFalse(w[[0, 1, 19]].any())
        self.assertTrue(np.allclose(y[2:19, 0], 0.1))
