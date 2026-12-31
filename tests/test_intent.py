"""The attack can recover before, after, or exactly at a decision."""

import unittest

try:
    import numpy as np
    import torch
except ImportError as e:
    raise unittest.SkipTest("Needs NumPy and PyTorch") from e

from research.duel import intent, compete, forecast, mind, warning, secondlook, lead


class Alert(unittest.TestCase):
    def test_look_precedes_first_unobserved_tick(self):
        x = np.zeros((50, 2, 152), "f")
        x[:, 1, 86] = 2
        x[17, 1, 86] = 1.5
        p = np.zeros((50, 3), "f")
        p[:, 1] = 0.85
        t = int(lead.timebase(50)[17])
        hit = dict(
            first=5, hit=16, returned=t - 16, denial=False, beaten=True, defender=dict(lead=[0.3, 0.5])
        )

        def check(game):
            return list(warning.examine(x, hit, 1, p, game, "tag"))

        data = check("G079")
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["delay"], 12)
        self.assertEqual(data[0]["delta"], -0.5)
        self.assertTrue(data[0]["returned"])
        self.assertEqual(warning.summarize(data)["12+"]["closing"], [1, 1])
        self.assertEqual(check("G081") + check("G100"), [])
        hit["returned"] -= 1
        self.assertEqual(check("G079"), [])

    def test_denial_does_not_invent_a_hold_or_a_late_loss(self):
        def one(t, h):
            return dict(tick=t, held=h, beaten=True, separated=True)

        row = dict(
            ticks=500,
            events=dict(
                carrier=dict(control=[[56, 70], [178, 204], [398, 440]]),
                defender=dict(
                    hits=[
                        one(20, False),
                        one(99, True),
                        one(214, False),
                        one(298, True),
                        one(441, False),
                    ]
                ),
            ),
        )
        d = secondlook.counts(row, "defender")
        self.assertEqual(d["all_tries"], 5)
        self.assertEqual(d["late_sustained"], 2)
        self.assertEqual(d["all_returned"], 2)
        self.assertEqual(d["all_returnedAfterHold"], 1)
        self.assertEqual(d["all_unfinished"], 1)
        self.assertEqual(d["all_convert"], 1)
        self.assertEqual(d["all_sentAway"], 1)

    def test_a_loose_ending_is_not_a_recovery(self):
        card = dict(
            ticks=250,
            events=dict(
                defender=dict(
                    control=[[30, 93], [96, 114]],
                    hits=[dict(tick=30, beaten=True, held=True, separated=True)],
                ),
                carrier=dict(control=[[0, 30], [130, 142]]),
            ),
        )
        row = dict(hit=30, elapsed=45)
        self.assertEqual(warning.next_owner(row, card), ("defender", True))
        row["elapsed"] = 64
        self.assertEqual(warning.next_owner(row, card), ("defender", False))
        row["elapsed"] = 75
        self.assertEqual(warning.next_owner(row, card), ("loose", True))
        marks = secondlook.counts(card, "defender")
        self.assertEqual(
            (marks["late_sustained"], marks["late_looseAfterLoss"], marks["late_oursAtEnd"]), (1, 1, 0)
        )
        card["events"]["defender"]["control"][-1][1] = 130
        self.assertEqual(warning.next_owner(row, card), ("held", True))
        self.assertEqual(secondlook.counts(card, "defender")["all_oursAtEnd"], 1)
        card["events"]["defender"]["control"].clear()
        self.assertEqual(secondlook.counts(card, "defender")["all_neverOurs"], 1)
        card["events"]["carrier"]["control"][-1][0] = 129
        self.assertEqual(warning.next_owner(row, card), ("carrier", False))

    def test_history_is_local_and_matches_the_offline_matrix(self):
        gen = np.random.default_rng(778)
        v = gen.normal(size=(2, 19, 152)).astype("f")
        r = gen.random((2, 19, 3)).astype("f")
        v[:, :, 17] = 2
        v[:, :, 82] = 3
        v[:, :, 10] = 1
        x = compete.features(*[mind.past(u, n) for u in (v, r) for n in (0, 1, 3)])
        q = np.concatenate([x, compete.closing(v, mind.past(v, 3))], -1)
        before = torch.tensor(q)
        self.assertTrue(forecast.active(before, "lead")[:, :, -4:].eq(0).all())
        self.assertTrue(torch.equal(forecast.active(before, "approach"), before))
        with self.assertRaises(ValueError):
            forecast.active(before[:, :, :70], "approach")
        head = intent.Read(None)
        for seat in (0, 1):
            head.reset()
            seq = v[seat]
            for t in range(seq.shape[0]):
                a = head.inputs(
                    seq[t : t + 1], seq[[max(t - 1, 0)]], seq[[max(t - 3, 0)]], r[seat, t : t + 1]
                )
                if t < 5:
                    self.assertIsNone(a)
                else:
                    np.testing.assert_allclose(a[0], q[seat, t], atol=1e-6)

    def test_risk_never_replaces_ownership_or_escapes_its_domain(self):
        unit = forecast.Contest(inputs=intent.SIZE)
        for p in unit.parameters():
            p.data.zero_()
        unit.net[-1].bias.data[-1] = 2.0
        bundle = unit.eval(), torch.zeros(intent.SIZE), torch.ones(intent.SIZE), "approach"
        head = intent.Read(bundle)
        z = np.zeros((1, 152), "f")
        z[0, 10] = 1
        r = np.array([[0, 0.8, 0.2]], "f")
        for _ in range(5):
            self.assertEqual(head.press(z, z, z, r, 0.2, 0.59), 0.2)
        self.assertGreater(head.press(z, z, z, r, 0.2, 0.59), 0.59)
        a = np.zeros((1, 8), "f")
        head.note(a, a)
        self.assertEqual(head.output[-2:], [1.0, 0.0])
        head.note(a, a + 1)
        self.assertEqual(head.output[-1], 1)
        np.testing.assert_allclose(r, [[0, 0.8, 0.2]])
        self.assertEqual(head.press(z, z, z, r, 0.99, 0.59), 0.99)
        self.assertEqual(head.output[-2], 0)
        z[0, 82] = 16
        self.assertEqual(head.press(z, z, z, r, 0.3, 0.59), 0.3)
        self.assertEqual(head.output, [0.0] * 4)
        head.reset()
        self.assertEqual(len(head.last), 0)
