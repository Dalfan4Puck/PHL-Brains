"""Fitting a route and judging a pickup are separate operations."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import freefit as train, freeice as ice, spar, rating


class Input(unittest.TestCase):
    def test_choice_has_sensors_only(self):
        state = np.zeros((2, spar.INPUT + 60), "f")
        state[:, 16:21] = [1, 1, 0, 0, 0]
        for name in train.REPRESENTATIONS:
            view, actions = train.features(state, name)
            self.assertEqual(view.shape[0], 2)
            self.assertEqual(actions.shape[:2], (2, ice.N))
            np.testing.assert_array_equal(actions[:, 0, :5], state[:, 16:21])
            self.assertFalse(actions[:, 0, 5:10].any())
            np.testing.assert_array_equal(actions[0, 1:, :5], ice.ACTIONS[1:])
            self.assertFalse(np.isnan(actions).any())
        with self.assertRaises(ValueError):
            train.features(state[:, :-1], "full")

    def test_trajectory_uses_both_repeats(self):
        y = np.zeros((4, ice.N + 1, len(ice.FIELDS)), "f")
        p = np.zeros((4, ice.N + 1, len(ice.TIMES), 4, 2), "f")
        p[:, 0] = 0.3
        p[:, -1] = 0.1
        y[:, 0, ice.F("ownTicks")] = 46
        y[:, -1, ice.F("ownTicks")] = 48
        a = train.targets(y, p)
        self.assertFalse(a[:, 0].any())
        p[:, [0, -1]] = p[:, [-1, 0]]
        y[:, [0, -1]] = y[:, [-1, 0]]
        np.testing.assert_allclose(train.targets(y, p), a)
        self.assertTrue(np.all(a[:, 1, 0] < 0))

    def test_held_rejected(self):
        with self.assertRaises(ValueError):
            train.candidates(dict(route=np.array([[14, 32, 0, 1]])), "cpu", False)

    def test_invalid_choice_and_checkpoint(self):
        with self.assertRaises(ValueError):
            train.read({}, {"version": train.VERSION, "passed": False})
        with self.assertRaises(ValueError):
            train.card(dict(scores=np.zeros((2, ice.N + 1, len(ice.FIELDS)))), np.array([1, ice.N]))


class Results(unittest.TestCase):
    def setUp(self):
        y = np.zeros((100, ice.N + 1, len(ice.FIELDS)), "f")
        for k, v in dict(first25=1, first50=1, ownTicks=50, movingTicks=20).items():
            y[:, 1, ice.F(k)] = v
        self.q = dict(scores=y, changes=np.zeros((100, ice.N + 1), int))
        self.moves = np.ones(100, int)

    def test_no_credit_without_input_change(self):
        r = train.card(self.q, self.moves)
        self.assertEqual((r["chosen"], r["added"], r["changed"]), (r["original"], 0, 0))
        self.assertFalse(train.qualifies(r))

    def test_cannot_trade_an_extra_goal_or_flip_for_pickups(self):
        self.q["changes"][:25, 1] = 1
        self.assertTrue(train.qualifies(train.card(self.q, self.moves)))
        for name, value in (("goal", -1), ("flips", 1)):
            self.q["scores"][10, 1, ice.F(name)] = value
            self.assertFalse(train.qualifies(train.card(self.q, self.moves)))
            self.q["scores"][10, 1, ice.F(name)] = 0
        self.q["changes"][0, 1] = 0
        self.assertFalse(train.qualifies(train.card(self.q, self.moves)))

    def test_direction_weights_reload(self):
        x = np.ones((3, spar.INPUT + 60), "f")
        method = "crossing"
        a, b = train.features(x, method)
        cfg = dict(inputs=a.shape[1], options=b.shape[-1], outputs=2, width=8)
        neural = rating.Rating(**cfg).eval()
        weights = {}
        for i in range(train.COUNT):
            for key, v in neural.state_dict().items():
                weights[f"{train.TAG}.{i}.{key}"] = v.numpy()
        for side, n in (("x", a.shape[1]), ("k", b.shape[-1])):
            weights[train.TAG + "." + side + "m"] = np.zeros(n, "f")
            weights[train.TAG + "." + side + "s"] = np.ones(n, "f")
        meta = dict(
            config=cfg,
            count=train.COUNT,
            version=train.VERSION,
            passed=True,
            practice=dict(partial=False, models=["", "", train.recount.BOTH_ENDS]),
            view=method,
            steps=train.STEPS[0],
            threshold=train.RISKS[0][0],
            penalty=train.RISKS[0][1],
        )
        read = train.read(weights, meta)
        expected = rating.unpack(weights, train.TAG, meta)(a, b)[0]
        self.assertTrue(torch.equal(expected, torch.tensor([read(t) for t in x])))
