"""Independent wrists choose a role on each view and use only the permitted player."""

import unittest
import torch
from research.duel import duelnet, rating, recount, run, wristduel as w


class Equipment(unittest.TestCase):
    def setUp(self):
        info = dict(
            models=[run.NIGHT3, run.SIX, recount.SWITCH, recount.SWITCH, *w.MODELS, "defender"],
            partial=False,
            held=10,
            stable=42,
            attempts=3400,
        )
        self.cfg = dict(
            info=info,
            version=duelnet.VERSION,
            config=w.DIMS,
            count=1,
            steps=1,
            threshold=0.0,
            penalty=0.0,
            accepted=["check", "protect", "straight"],
        )

    def test_require_complete_independent_evidence(self):
        for roles in ([], ["straight", "protect"], ["check", "check"], ["unknown"]):
            with self.assertRaises(ValueError):
                w.validate(self.cfg, roles)
        w.validate(self.cfg, ["check", "protect"])
        self.cfg["accepted"] = ["check"]
        with self.assertRaises(ValueError):
            w.validate(self.cfg, ["protect"])
        for i in ({"partial": True}, {"held": 0}, {"attempts": 3399}, {"models": ["defender"]}):
            with self.assertRaises(ValueError):
                w.validate(dict(self.cfg, info=dict(self.cfg["info"], **i)), ["check"])

    def test_use_the_same_ratings_at_match_time(self):
        torch.manual_seed(881)
        x = torch.randn(14, 175)
        k = torch.randn(14, 3, 42)
        games = torch.arange(len(x))
        out = {}
        expected = {}
        for i, role in enumerate(("protect", "check"), start=1):
            y = torch.randn(len(x), 3, len(duelnet.PLAY))
            m = rating.Lesson(x, k, y, games, games >= 0, 816 + i).fit(1, 3)
            expected[i] = rating.choices(m.rate(), 0.0, 0.0)
            out.update(m.pack("encounter." + role))
        call = w.choose(out, self.cfg, ["check", "protect"])
        defender = w.choose(out, self.cfg, ["check"])
        for j in range(len(x)):
            args = (x[j].numpy(), k[j].numpy())
            for role in (1, 2):
                move, v = call(*args, role)
                self.assertEqual(move, int(expected[role][0][j]))
                self.assertAlmostEqual(v, float(expected[role][1][j]), places=5)
                self.assertEqual(defender(*args, role), (0, 0.0) if role == 1 else (move, v))
            with self.assertRaises(ValueError):
                call(*args, 0)
