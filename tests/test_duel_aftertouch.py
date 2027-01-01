import unittest
from unittest.mock import patch
import numpy as np

from research.duel import aftertouch, deflect, horizon, outlook, remember


class ExtraTime(unittest.TestCase):
    def test_forecasts_do_not_come_from_same_game(self):
        g = np.arange(1, 41)
        groups = outlook.which(g)
        for i in range(6):
            use, held = horizon.fold(g, i if i < 5 else None)
            np.testing.assert_array_equal(held, groups == i)
            self.assertFalse((held & use).any())

    def test_add_two_future_clocks_relative_to_both_repeats(self):
        q = np.zeros((4, deflect.N + 1, 2), "f")
        q[:, 1, 0] = 1.0
        q[:, 0, 0] = 0.25
        q[:, -1, 0] = 0.75
        q[:, 4, 1] = 0.625
        with patch.object(
            aftertouch.glidefit, "train_labels", return_value=np.zeros((4, deflect.N, 1), "f")
        ):
            target, _ = aftertouch.forecast_labels(None, None, q, q)
        self.assertFalse(target[:, 0].any())
        np.testing.assert_array_equal(target[:, 1, -2], 0.5)
        np.testing.assert_array_equal(target[:, 4, -1], 0.625)

    def test_delayed_loss_can_outweigh_the_first_tap(self):
        n = len(remember.COLUMNS) + 12
        pred = np.zeros((3, 3, deflect.N, n + 2), "f")
        available = np.ones((3, deflect.N), bool)
        urgent = np.zeros(3, bool)
        pred[:, :, 1, 12 + remember.COLUMNS.index("margin")] = 0.4
        pred[:, 0, 1, -1] = 1.0
        pred[:, 1:, 2, -2] = 0.6
        available[2, 2] = False
        old, _ = remember.rank(pred[..., :n], available, urgent, 0.1, 0.63)
        new, _ = remember.rank(pred, available, urgent, 0.1, 0.63, longer=True)
        np.testing.assert_array_equal(old, [1, 1, 1])
        np.testing.assert_array_equal(new, [0, 2, 1])
        with self.assertRaises(ValueError):
            remember.rank(pred, available, urgent, 0.1, 0.63)

    def test_forecast_alone_cannot_pass(self):
        q = dict.fromkeys(
            (
                "gf",
                "ga",
                "danger",
                "moving",
                "lateMargin",
                "race",
                "away",
                "reversals",
                "forecastMargin",
            ),
            0,
        )
        new = dict(q, moving=1, lateMargin=1, forecastMargin=1)
        card = dict(original=q, repeat=dict(q), chosen=new, changed=10)
        self.assertTrue(aftertouch.qualified(card, "carrier"))
        card["repeat"]["forecastMargin"] = 1
        self.assertFalse(aftertouch.qualified(card, "carrier"))
        card["repeat"]["forecastMargin"] = 0
        new["race"] = 1
        self.assertFalse(aftertouch.qualified(card, "carrier"))
