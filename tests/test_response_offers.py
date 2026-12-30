"""Checks for the optional live-checkpoint and learned shooter interface."""
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(find_spec("torch") and find_spec("numpy"), "Offline packages")
class OfferTests(TestCase):
    def line(self, offer=None):
        import numpy as np
        from research.brain.player import Player
        from research.response.team import Team, WAY

        class Hand:
            def __init__(self):
                self.reset()

            def reset(self):
                self.pupil = SimpleNamespace(base=SimpleNamespace())
                self.plan, self.events = None, []

            def step(self, obs, mask):
                out = np.zeros((4, 8), "f")
                out[mask > 0, 7] = 11
                return out

        class Shooter:
            def reset(self):
                self.got = []

            def __call__(self, obs, seat, last):
                self.got.append(last.tolist())
                obs[:] = -1
                last[:] = 0
                return offer

        return Team(Player(seed=9, **WAY), [Hand() for _ in range(4)], shooter_factory=Shooter)

    def poses(self):
        import numpy as np

        obs = np.zeros((4, 152), "f")
        obs[:, [10, 14]] = 1
        obs[:, [16, 17]] = 8
        obs[:, 25] = 1.7
        obs[:, 29] = 6.3
        obs[:, 18] = 0.075
        obs[0, 16:18] = 1.5
        obs[0, 29] = 0.2
        return obs, np.array([1, 1, 2, 2])

    def test_twelve_orders_then_reacquire_and_remember_real_action(self):
        import numpy as np
        import torch
        from research.brain.net import encode

        torch.set_num_threads(1)
        plan = np.zeros((12, 8), "f")
        plan[:, 1] = 1
        plan[:, 7] = np.arange(12) + 12
        line, (obs, roles) = self.line(plan), self.poses()
        original = obs.copy()
        line.reset()
        for t in range(21):
            if t == 3:
                obs[0, 29] = 6.3
                obs[1, 29] = 0.1
                obs[1, 16:18] = 1.6
            elif t == 11:
                obs[:] = original
            before = obs.copy()
            out = line.step(obs, roles)
            np.testing.assert_array_equal(obs, before)
            np.testing.assert_array_equal(out[1:], line.base[-1][1:])
            if t in range(1, 13) or t == 20:
                np.testing.assert_array_equal(out[0], plan[(t - 1) % 19])
            else:
                self.assertEqual(out[0, 7], 11)
            a = line.actor.brain.cells
            self.assertTrue(torch.equal(line.actor.memory[0, 0, a:a + 4], encode(torch.tensor(out[0])) + 1))
        self.assertEqual(line.begins, [[1, 0], [20, 0]])
        self.assertEqual(line.offers.call[0].got[0][7], 11)
        self.assertEqual(line.trace()["swings"].sum(), 13)
        line.reset()
        self.assertEqual(line.offers.call[0].got, [])
        self.assertIsNone(line.offers.plan)

    def test_skip_a_seat_without_reusing_the_previous_heading(self):
        import numpy as np
        from research.response.team import Offers

        class Read:
            def reset(self):
                self.n = 0

            def __call__(self, obs, i, prev):
                self.n += 1
                return None

        obs, roles = self.poses()
        offers = Offers(Read)
        for t in [1, 2, 5]:
            offers.ask(obs, 1, t, np.zeros((4, 8)))
        self.assertEqual(offers.call[1].n, 1)
        self.assertEqual(offers.call[0].n, 0)
        offers.seat = 1
        offers.plan = np.zeros((12, 8))
        roles[1] = 0
        self.assertEqual(offers.locked(obs, roles), -1)
        self.assertIsNone(offers.plan)

    def test_reject_invalid_trajectory_before_first_order(self):
        import numpy as np

        for offer in [np.zeros((11, 8)), np.full((12, 8), np.nan), np.full((12, 8), 5)]:
            line, (obs, roles) = self.line(offer), self.poses()
            line.step(obs, roles)
            with self.assertRaisesRegex(ValueError, "twelve"):
                line.step(obs, roles)

    def test_changing_model_is_opt_in(self):
        from research.brain.player import Player
        from research.response.team import training_factory, NAME

        brain = Player().brain
        with patch("research.response.team.verify") as verify, patch("research.response.team.arm"):
            make = training_factory("test", brain)
            verify.assert_called_once_with("test", release=True)
            left, right = make(seed=3), make(seed=4)
            self.assertIs(left.actor.brain, brain)
            self.assertIsNot(left.actor.memory, right.actor.memory)
            self.assertNotEqual(left.name, NAME)
            self.assertIsNone(left.offers)
            with self.assertRaisesRegex(ValueError, "practice brain"):
                training_factory("test", None)
