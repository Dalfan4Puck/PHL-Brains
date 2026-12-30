"""Tests for research/brain/offers.py: arm e of hands.py, Read with the offers of our shooter. The stand-in for Read holds the stick still, and nobody needs his weights."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


class Hand:
    """Read, but he only holds the stick at 11 degrees."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.pupil, self.plan, self.events = SimpleNamespace(base=SimpleNamespace()), None, []

    def step(self, obs, mask):
        import numpy as np
        out = np.zeros((4, 8), "f4")
        out[mask > 0, 7] = 11
        return out


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "PyTorch is not installed")
class ArmE(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(box.cleanup)
        self.box = Path(box.name)

    def play(self, folder, offers, seconds=2):
        """Start 1 of the list in our pond, with a small brain and this shooter."""
        from research.brain import hands, net, offers as e
        from research.brain.fixed import fixed
        from research.brain.player import Player
        from research.response import team
        brain, here = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(__file__).parents[1] / "research" / "response" / "team.py"

        def factory(weights, path, *, shooter_factory):
            self.assertEqual((weights, path), ("weights", here))
            return lambda seed: team.Team(Player(brain, seed=seed, **team.WAY), [Hand() for _ in range(4)], shooter_factory=shooter_factory, name="Read practice + offers")

        said = []
        with (mock.patch.object(team, "training_factory", factory), mock.patch.object(team, "verified_brain", lambda path: path), mock.patch.object(e.shooter, "Offers", offers),
              mock.patch.object(team, "select", lambda obs, roles, *_: 0), mock.patch.object(team, "synchronise", lambda *_: None)):
            name, leg = e.team("weights", here)
            whole = hands.play(self.box / folder, {"e": (name, leg)}, starts=fixed("hands", 1), seconds=seconds, game=False, say=said.append)
        return whole, name, "\n".join(said)

    def test_his_offers_are_played_and_written_down(self):
        import numpy as np
        from research.brain import hands
        book = []

        class Offers:
            """One swing in the sixth decision, and one as soon as he is asked again after it."""

            def __init__(self):
                self.began = []

            def reset(self):
                pass

            def __call__(self, obs, seat, last):
                t = round(float(obs[seat, 0]) * 30)
                if t < 5:
                    return None
                plan = np.repeat(last[None], 12, 0)
                plan[:, 5:] = np.column_stack((np.zeros(12), np.arange(12) + 20, np.full(12, 3. * len(self.began))))
                self.began.append(dict(t=t, who=seat, score=.5, swing=7))
                book.append(plan)
                return plan

        whole, name, said = self.play("smoke", Offers)
        self.assertTrue(whole, said)
        self.assertRegex(name, "^READ \\+ OFFERS .* bb04419f[0-9a-f]{56} [0-9a-f]{64}$")
        mark = json.loads((self.box / "smoke" / "e" / "001.json").read_text(encoding="utf-8"))
        self.assertEqual([(b["t"], b["who"], b["swing"]) for b in mark["began"]], [(5, 0, 7), (24, 0, 7), (43, 0, 7)])
        self.assertEqual((mark["who"], mark["gave"]), (name, [36, 24]))
        with np.load(self.box / "smoke" / "e" / "001.npz", allow_pickle=False) as z:
            gave, played = z["gave"], z["played"][:, mark["side"]]
        np.testing.assert_allclose(played[5:17, 0], book[0])
        np.testing.assert_allclose(played[24:36, 0], book[1])
        self.assertEqual(gave[:, 0].tolist(), [2] * 5 + ([1] * 12 + [2] * 7) * 2 + [1] * 12 + [2] * 5)
        self.assertFalse(gave[:, 1:].any())
        self.assertIn("with Read and our offers", "\n".join(hands.lines([self.box / "smoke"])))

    def test_a_shooter_who_counts_wrong_is_found(self):
        import numpy as np

        class Offers:
            began = []

            def reset(self):
                pass

            def __call__(self, obs, seat, last):
                return np.repeat(last[None], 12, 0)

        whole, _, said = self.play("wrong", Offers, seconds=1)
        self.assertIn("do not agree on who began", said)


if __name__ == "__main__":
    unittest.main()
