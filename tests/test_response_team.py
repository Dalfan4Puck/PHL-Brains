"""DUET-2 checks without a download, game or practice files."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless


@skipUnless(
    find_spec("torch") and find_spec("numpy"), "Uses the offline match packages"
)
class TeamTests(TestCase):
    def poses(self):
        import numpy as np

        obs = np.zeros((4, 152), dtype="f")
        obs[:, [10, 14]] = 1.0
        obs[:, [16, 17]] = 8.0
        obs[:, 25] = 1.7
        obs[:, 29] = 6.3
        obs[:, 18] = 0.075
        return obs, np.array([1, 1, 2, 2])

    def test_anticipates_incoming_pass_but_skips_absent_and_fallen_seats(self):
        from research.response.team import select

        obs, roles = self.poses()
        self.assertEqual(select(obs, roles), -1)
        obs[3, 20] = -18.0
        self.assertEqual(select(obs, roles), 3)
        obs[3, 9] = 1
        self.assertEqual(select(obs, roles), -1)
        roles[3] = 0
        obs[3, 9] = 0
        self.assertEqual(select(obs, roles), -1)

    def test_only_retain_a_stroke_near_the_puck(self):
        from research.response.team import select

        obs, roles = self.poses()
        obs[:2, 16:18] = 1.5
        obs[:2, 29] = [1.15, 0.16]
        self.assertEqual(select(obs, roles, 0, True), 0)
        obs[0, 29] = 2
        self.assertEqual(select(obs, roles, 0, True), 1)
        obs[:, 18] = 1.8
        self.assertEqual(select(obs, roles, 1, True), -1)

    def test_single_inference_and_feedback_on_the_correct_player(self):
        import numpy as np
        import torch

        from research.brain import net
        from research.response.team import Team

        class Actor:
            def __init__(self):
                self.brain = SimpleNamespace(pick=[torch.nn.Identity()], cells=5)
                self.reset()

            def reset(self):
                self.calls = 0
                self.memory = torch.zeros(1, 4, 10)

            def step(self, obs, roles):
                self.brain.pick[0](torch.zeros((1, 4, 72)))
                self.calls += 1
                return np.zeros((4, 8), dtype="f")

        class Wrist:
            def __init__(self):
                self.plan, self.events = None, []
                self.pupil = SimpleNamespace(base=SimpleNamespace())

            def reset(self):
                self.plan, self.events = None, []

            def step(self, obs, mask):
                (i,) = np.flatnonzero(mask)
                out = np.zeros((4, 8), dtype="f")
                out[i, 5:] = [-1.0, 44.0, -60.0]
                return out

        actor, wrists = Actor(), [Wrist() for _ in range(4)]
        line = Team(actor, wrists)
        obs, roles = self.poses()
        sequence = [-1, 0, 2, 3, 2, 1, -1]
        for i in sequence:
            view = obs.copy()
            if i >= 0:
                view[i, 16:18] = 1.6
                view[i, 29] = 0.2
            u = line.step(view, roles)
            self.assertEqual(line.current, i)
            self.assertFalse(u[np.arange(4) != i].any())
            if i >= 0:
                self.assertEqual(u[i, 7], -60)
                self.assertTrue(
                    torch.equal(
                        actor.memory[0, i, 5:9], net.encode(torch.tensor(u[i])) + 1
                    )
                )
        self.assertEqual(actor.calls, len(sequence))
        self.assertEqual(len(actor.brain.pick[0]._forward_hooks), 0)
        self.assertEqual(line.sent, sequence)
        line.reset()
        self.assertEqual(line.current, -1)
        self.assertEqual(line.sent, [])

    def test_audit_detects_change_to_second_skater_on_blue(self):
        import numpy as np

        from research.response.duet import validate
        from research.response.team import NAME

        roles = [1, 1, 2, 2, 3] * 2
        cmd = np.zeros((3, 10, 12), dtype="f")
        cmd[1, 8, 7] = 46
        trace = {
            "hybrid": NAME,
            "base": np.zeros((3, 4, 8), dtype="f"),
            "selected": np.array([-1, 3, -1]),
            "begins": np.array([[1, 3]]),
        }
        self.assertEqual(validate(trace, cmd, roles, 1).tolist(), [1, 1, 12, 1])
        cmd[1, 5, 6] = 5
        with self.assertRaisesRegex(ValueError, "outside"):
            validate(trace, cmd, roles, 1)
        cmd[1, 5, 6] = 0
        trace["begins"][0, 1] = 1
        with self.assertRaisesRegex(ValueError, "wrong seat"):
            validate(trace, cmd, roles, 1)

    def test_distinguish_the_brains_own_orders_from_carries_and_shots(self):
        import numpy as np

        from research.response.duet import controller_mask

        trace = {
            "selected": np.array([-1, 0, 0, 3, 2, -1]),
            "swings": np.array([0, 0, 1, 1, 0, 0], bool),
        }
        self.assertEqual(
            controller_mask(trace).tolist(),
            [
                [0, 0, 0, 0],
                [2, 0, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 2, 0],
                [0, 0, 0, 0],
            ],
        )
        trace["swings"][0] = True
        with self.assertRaisesRegex(ValueError, "unselected"):
            controller_mask(trace)

    def test_reject_an_unverified_night_or_a_truncated_file(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from research.response.team import verified_brain

        with TemporaryDirectory() as folder:
            path = Path(folder) / "brain.npz"
            path.write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "night-2"):
                verified_brain(path)
