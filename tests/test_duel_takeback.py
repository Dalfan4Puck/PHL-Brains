import unittest

import numpy as np
import torch

from research.duel import denial, repoke, takeback as t


class TwoLengths(unittest.TestCase):
    def test_hold_must_have_been_observed_on_the_first_window(self):
        y = np.zeros((1, 8, len(denial.FIELDS)), "f")
        y[0, -1, denial.FIELDS.index("held")] = 1
        z, w = t.targets(y, False)
        self.assertEqual(z[0, 0, t.LABELS.index("held")], 0.5)
        self.assertEqual(w[0, t.LABELS.index("held")], 1)
        self.assertEqual(w[0, t.LABELS.index("laterOwn")], 0)
        self.assertEqual(w[0, t.LABELS.index("goalAgainst")], 0)

    def test_clock_only_counted_once(self):
        y = np.zeros((1, 8, len(repoke.FIELDS)), "f")
        for k, v in dict(clock=400, own=0.375, held=1, laterOwn=125, goal=-1).items():
            y[..., repoke.FIELDS.index(k)] = v
        z, w = t.targets(y, True)
        self.assertEqual(z[0, 0, t.LABELS.index("own")], 0.25)
        self.assertEqual(z[0, 0, t.LABELS.index("laterOwn")], 1.25)
        self.assertEqual(z[0, 0, t.LABELS.index("goalAgainst")], 1)
        self.assertEqual(w[0, t.LABELS.index("held")], 0)
        y[..., repoke.FIELDS.index("laterOwn")] = 180
        with self.assertRaises(ValueError):
            t.targets(y, True)

    def test_missing_label_does_not_imply_a_loss(self):
        v = torch.zeros((2, 7, len(t.LABELS)), requires_grad=True)
        y = torch.zeros_like(v)
        mask = torch.ones((2, len(t.LABELS)))
        mask[0, t.LABELS.index("held")] = 0
        mask[1, t.LABELS.index("laterMoving")] = 0
        t.loss(v, y, mask).backward()
        self.assertEqual(v.grad[0, :, t.LABELS.index("held")].abs().sum().item(), 0)
        self.assertEqual(v.grad[1, :, t.LABELS.index("laterMoving")].abs().sum().item(), 0)
        self.assertGreater(v.grad[1, :, t.LABELS.index("held")].abs().sum().item(), 0)

    def test_take_the_win_or_clear_the_threat(self):
        p = torch.zeros(3, 6, 7, len(t.LABELS))
        p[:, :5, :, t.LABELS.index("pastBlade")] = 0.8
        p[:, :, 2, t.LABELS.index("clearedFull")] = 0.90
        p[:, :, 2, t.LABELS.index("deniedFull")] = 0.90
        p[:, 0, 0, t.LABELS.index("held")] = 0.8
        p[:, 1, 2, t.LABELS.index("goalAgainst")] = 0.5
        p[:, 2, 2, t.LABELS.index("snap")] = 0.18
        p[:, 3, 1, t.LABELS.index("recovered")] = 1
        p[:, 3, 1, t.LABELS.index("own")] = 0.5
        self.assertEqual(t.decide(p)[0].tolist(), [0, 0, 0, 1, 2, 0])
        self.assertEqual(t.decide(p, False)[0].tolist(), [2, 0, 0, 1, 2, 2])

    def test_control_repeats_are_never_playable(self):
        scores = np.zeros((1, 8, len(repoke.FIELDS)), "f")
        scores[0, :, repoke.FIELDS.index("clock")] = 400
        scores[0, -1, repoke.FIELDS.index("own")] = 0.05
        table = dict(scores=scores, changes=np.zeros((1, 8)))
        subset = np.array([True])
        a = t.compare(table, np.array([0]), subset)
        b = t.compare(table, np.array([1]), subset)
        for k in ("first", "second"):
            self.assertEqual(a[k]["margin"], 0)
        self.assertEqual(b["second"]["margin"], -0.2)
        self.assertFalse(b["passed"])

    def test_reproduction_checks_comparisons_and_setup(self):
        before = dict(
            moving=1,
            deniedFull=1,
            clean=1,
            wonFull=0,
            clearedFull=1,
            laterOwn=0.5,
            gf=1,
            ga=0,
            reversals=1,
        )
        row = dict(n=20, active=10, before=before, after=dict(before, laterOwn=1), margin=0.2)
        config = dict(
            seed=3,
            steps=1,
            count=2,
            horizon=120,
            duration=6,
            method=t.VERSION,
            practice=dict(partial=False),
            short=dict(partial=False),
        )
        labels = dict(full=dict(passed=False), without=dict(first=row, second=row))
        record = dict(comparisons=labels, cfg=config)
        self.assertTrue(t.reproduce(record, labels, config))
        for args in [
            (dict(labels, full=dict(passed=True)), config),
            (labels, dict(config, steps=2)),
            (labels, dict(config, ordinary={})),
            (labels, dict(config, practice=dict(partial=True))),
        ]:
            with self.assertRaises(ValueError):
                t.reproduce(record, *args)

    def test_no_takeaway_gain_at_cost_of_goals_or_mobility(self):
        a = dict(
            moving=2,
            deniedFull=1,
            clean=4,
            wonFull=1,
            clearedFull=1,
            laterOwn=0.5,
            gf=1,
            ga=0,
            reversals=3,
        )
        b = dict(a, laterOwn=2)
        row = dict(n=18, active=11, before=a, after=b, margin=1)
        self.assertTrue(t.qualify(row))
        for k, v in dict(ga=1, clean=3, moving=1, reversals=5, clearedFull=0, gf=0).items():
            self.assertFalse(t.qualify(dict(row, after=dict(b, **{k: v}))))
