"""100 Hz scoring on made-up shifts. Every match table starts with these counters."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None


def rink(n):
    """Two full lines standing in a row, 20 m from a still puck, for n ticks.

    Columns follow Report in phl_brains/ctu/host/Lineup.cs. The last array holds the contacts
    of each tick: blade, impulse, boards, net, backhand, forehand, body and pads.
    """
    raw = np.zeros((n, 623), "f")
    raw[:, 4:6] = 10, 0.05
    b = np.zeros((n, 10, 48), "f")
    b[:, :5, 0], b[:, 5:, 0] = 1, -1
    b[:, :, [1, 10, 28]] = 1
    b[:, [4, 9], 2] = 1
    b[:, :, [4, 22]] = -10
    b[:, :, [6, 24]] = 8 * np.arange(10)[:, None] - 36
    return raw, b, np.zeros((n, 10, 8), "f")


def reach(b, i, p, x=0.0):
    """Put a player's blade x metres beside the puck and the body behind it."""
    b[:, i, 22:25] = p[:, :3] + np.array([x, -0.118, -1.328], "f")
    b[:, i, 4:7] = b[:, i, 22:25]


def shift():
    """Slot 0 holds the puck for 1.2 s and passes 4 m. Slot 1 shoots from 12 m and scores."""
    from phl_brains.ctu.protocol import Frame, timing

    raw, b, h = rink(300)
    p = raw[:, 4:10]
    p[:, 0] = np.interp(np.arange(300), [119, 159], [-2.5, 1.5])
    p[:, 2] = 28
    p[119:159, 3] = 10
    p[237:, 2] += 0.2 * np.arange(63)
    p[237:, 5] = 20
    raw[299, 11] = 1
    reach(b, 0, p[:1])
    reach(b, 1, p[159:160])
    # Forehand touches, then backhand touches. One of them lasts two ticks.
    for i, face, ticks in ((0, 5, [0, 20, 40, 41, 60, 80, 100, 119]), (1, 4, [159, 180, 200, 220, 237])):
        h[ticks, i, 0] = h[ticks, i, face] = 1
        h[ticks, i, 1] = 0.2
    # Slot 5 sprints into the boards behind the net.
    b[50:70, 5, 19] = h[70:73, 5, 2] = h[71:73, 5, 3] = 1
    # The host adds contacts up within each 30 Hz step, then starts again.
    steps = np.cumsum([0] + [timing(t) for t in range(90)])
    body = np.zeros((300, 10, 60), "f")
    body[:, :, :48] = b
    for a, z in zip(steps[:-1], steps[1:], strict=True):
        body[a:z, :, 50:58] = h[a:z].cumsum(0)
    raw[:, 19:619] = body.reshape(300, 600)
    seen = np.r_[0, steps[1:] - 1]
    frames = [Frame(raw[t, :12].copy(), raw[t, 12:19].copy(), body[t, :, :48], body[t, :, 48:]) for t in seen]
    return frames, raw


@unittest.skipUnless(np is not None, "Optional NumPy checks for 100 Hz scoring")
class Contacts(unittest.TestCase):
    def setUp(self):
        from phl_brains.ctu import score

        self.score = score
        self.raw, self.b, self.h = rink(60)
        self.p = self.raw[:, 4:10]
        self.p[:, 0] = 0
        reach(self.b, 1, self.p)

    def control(self):
        """(start, end, slot) for each stretch of contact control."""
        owner = self.score.custody(self.p, self.b, self.h)
        cuts = np.r_[0, np.flatnonzero(np.diff(owner)) + 1, len(owner)].tolist()
        return [(a, z, int(owner[a])) for a, z in zip(cuts[:-1], cuts[1:], strict=True) if owner[a] >= 0]

    def test_a_touch_gives_300_ms_of_control(self):
        self.h[10, 1, :2] = 1, 0.004
        self.assertEqual(self.control(), [(10, 41, 1)])
        self.h[30, 1, :2] = 1, 0.004
        self.assertEqual(self.control(), [(10, 60, 1)])
        self.h[:, 1, 1] = 0.002
        self.assertEqual(self.control(), [])

    def test_the_next_contact_decides(self):
        reach(self.b, 6, self.p, 0.5)
        reach(self.b, 9, self.p, 0.5)
        blade, body, pads = 0, 6, 7
        for hits, after in (
            ([(6, blade)], [(20, 51, 6)]),
            ([(1, blade), (6, blade)], []),
            ([(6, blade), (9, pads)], []),
            ([(9, blade)], []),
            ([(9, pads)], []),
            ([(1, body)], []),
        ):
            self.h[:] = 0
            self.h[10, 1, :2] = 1, 0.1
            for i, part in hits:
                self.h[20, i, part] = 1
                self.h[20, i, 1] = 0.1 * (part == blade)
            with self.subTest(hits=hits):
                self.assertEqual(self.control(), [(10, 20, 1), *after])
        self.h[:] = 0
        self.h[10, 1, :2] = 1, 0.1
        self.h[20, 6, :2] = 1, 0.002  # Too light to matter.
        self.assertEqual(self.control(), [(10, 41, 1)])

    def test_control_needs_a_close_low_puck_and_an_upright_skater(self):
        self.h[10, 1, :2] = 1, 0.1
        for x, held in ((0.87, True), (0.89, False), (0, True)):
            reach(self.b, 1, self.p, x)
            self.assertEqual(bool(self.control()), held, x)
        for speed, held in ((7.9, True), (8.1, False)):
            self.p[:, 3] = speed
            self.assertEqual(bool(self.control()), held, speed)
        self.b[:, 1, 11] = 4
        self.assertTrue(self.control())
        for height, held in ((0.51, False), (0.49, True)):
            self.p[:, 1] = height
            reach(self.b, 1, self.p)
            self.assertEqual(bool(self.control()), held, height)
        for name, column in (("goalie", 2), ("fallen", 3)):
            self.b[:, 1, column] = 1
            self.assertFalse(self.control(), name)
            self.b[:, 1, column] = 0

    def test_hard_release_speed_floor(self):
        from phl_brains.ctu.protocol import Frame

        def releases(slot, speed, pace=0.0, push=0.2, follow=False, touch=None):
            raw, b, h = rink(40)
            p = raw[:, 4:10]
            side = 1 if slot < 5 else -1
            p[:, 0] = 0
            p[:, 5] = side * pace
            b[:, slot, 13] = side * pace
            reach(b, slot, p)
            p[20:, 2] = side * speed * 0.01 * np.arange(20)
            p[20:, 5] = side * speed
            if follow:
                reach(b, slot, p)
            h[19:21, slot, 0] = 1
            h[19:21, slot, 1] = push / 2
            if touch:
                h[touch][:2] = 1, 0.01
            first = Frame(raw[0, :12], raw[0, 12:19], b[0], np.zeros((10, 12)))
            return [(e["tick"], e["actor"], e["toward"]) for e in self.score.shots(first, raw, b, h)]

        for slot in (1, 6):
            hard = [(20, slot, True)]
            self.assertEqual(releases(slot, 13.9), [])
            self.assertEqual(releases(slot, 14.1), hard)
            # It has to beat the skater's own speed, leave the blade and stay free for 80 ms.
            self.assertEqual(releases(slot, 14.1, pace=11.2), [])
            self.assertEqual(releases(slot, 14.1, pace=10.8), hard)
            self.assertEqual(releases(slot, 14.1, push=0.1), [])
            self.assertEqual(releases(slot, 14.1, follow=True), [])
            self.assertEqual(releases(slot, 14.1, touch=(20, 2)), [])
            self.assertEqual(releases(slot, 14.1, touch=(28, 2)), [])
            self.assertEqual(releases(slot, 14.1, touch=(29, 2)), hard)
            self.assertEqual(releases(slot, 14.1, touch=(25, slot)), [(25, slot, True)])

    def test_team_transfers(self):
        def passes(gap=50, metres=2.1, to=2, touch=None):
            raw, b, h = rink(300)
            raw[10:, 4] += metres
            if touch:
                h[30, touch[0], touch[1]] = 1
            owner = np.repeat([1, -1, to, -1], [10, gap, 10, 280 - gap])
            events = self.score.transfers(raw[:, 4:10], b, h, owner)
            return [(e["tick"], e["actor"], e["receiver"]) for e in events]

        self.assertEqual(passes(), [(60, 1, 2)])
        self.assertEqual(passes(gap=199), [(209, 1, 2)])
        self.assertEqual(passes(touch=(3, 0)), [(60, 1, 2)])
        for change in (
            dict(gap=200),
            dict(metres=1.9),
            dict(to=6),
            dict(touch=(6, 0)),
            dict(touch=(9, 7)),
        ):
            with self.subTest(**change):
                self.assertEqual(passes(**change), [])

    def test_whole_shift(self):
        frames, raw = shift()
        metrics, events = self.score.measure(frames, raw)
        passer = dict(contacts=7, forehandTicks=8, controlTicks=119, carries=1, longestTicks=119)
        passer |= dict(retentionChances=1, retained=1, exits=1, transfers=1)
        shooter = dict(contacts=5, backhandTicks=5, controlTicks=78, carries=1, longestTicks=78, exits=1)
        shooter |= dict(releases=1, toward=1, distant=1, shots=1, targets=1, placed=1, longTargets=1)
        rival = dict(sprintTicks=20, wallTicks=3, netTicks=2)
        counted = [{k: v for k, v in row.items() if v} for row in metrics]
        self.assertEqual(counted, [passer, shooter, {}, {}, {}, rival, {}, {}, {}, {}])
        self.assertEqual(
            [(e["event"], e["tick"], e["actor"], e.get("outcome") or e.get("result")) for e in events],
            [
                ("carry", 0, 0, "handoff"),
                ("transfer", 159, 0, None),
                ("carry", 159, 1, "shot"),
                ("release", 237, 1, None),
                ("shot", 237, 1, "goal"),
            ],
        )

    def test_both_clocks_must_agree(self):
        frames, raw = shift()
        for a, b in ((frames, raw[:-1]), (frames[:-1], raw)):
            with self.assertRaisesRegex(ValueError, "clock mismatch"):
                self.score.measure(a, b)
        raw[1, 19 + 50] = 0
        with self.assertRaisesRegex(ValueError, "Negative"):
            self.score.measure(frames, raw)
        frames[5].f[4] += 0.01
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            self.score.measure(frames, raw)


@unittest.skipUnless(np is not None, "Optional NumPy checks for 100 Hz scoring")
class Carries(unittest.TestCase):
    def setUp(self):
        from phl_brains.ctu import possession

        self.possession = possession
        self.raw, self.b, self.h = rink(400)
        self.p = self.raw[:, 4:10]
        reach(self.b, 1, self.p)

    def play(self, slots, ticks, events=()):
        """Score a list of owners, each for a number of ticks. The puck is free after that."""
        owner = np.repeat([*slots, -1], [*ticks, 400 - sum(ticks)])
        return self.possession.summarize(self.raw, self.b, self.h, owner, events)

    def ending(self, *args):
        return self.play(*args)[1][0]["outcome"]

    def test_eight_ticks_start_a_spell_and_a_short_bobble_keeps_it(self):
        def runs(slots, ticks, touch=None, away=1.7):
            owner = np.repeat(slots, ticks)
            contacts = np.zeros((len(owner), 10), bool)
            if touch:
                contacts[touch] = True
            gap = np.full(contacts.shape, 0.1)  # The others wait beside the puck.
            gap[:, 1] = away
            return self.possession.runs(owner, contacts, gap)

        self.assertEqual(runs([-1], [20]), [])
        self.assertEqual(runs([-1, 1, -1], [5, 7, 5]), [])
        self.assertEqual(runs([-1, 1, -1], [5, 8, 5]), [(5, 13, 1)])
        self.assertEqual(runs([1, -1, 1], [7, 1, 7]), [])
        self.assertEqual(runs([1, 6], [10, 10]), [(0, 10, 1), (10, 20, 6)])
        bobble = [1, -1, 1], [10, 25, 10]
        self.assertEqual(runs(*bobble), [(0, 45, 1)])
        self.assertEqual(runs(*bobble, touch=(20, 1)), [(0, 45, 1)])
        for change in (dict(touch=(10, 6)), dict(touch=(35, 0)), dict(away=1.8)):
            with self.subTest(**change):
                self.assertEqual(runs(*bobble, **change), [(0, 10, 1), (35, 45, 1)])
        self.assertEqual(runs([1, -1, 1], [10, 26, 10]), [(0, 10, 1), (36, 46, 1)])

    def test_turnover_or_handoff(self):
        """The next spell within two seconds decides. Only a lost puck counts against the hold."""
        for slots, ticks, outcome in (
            ([1, -1, 6], [50, 199, 20], "turnover"),
            ([1, -1, 6], [50, 200, 20], "loose"),
            ([1, -1, 6], [50, 100, 7], "loose"),
            ([1, -1, 2], [50, 199, 20], "handoff"),
            ([1], [50], "loose"),
            ([-1, 1], [150, 50], "loose"),
            ([-1, 1], [151, 50], "cutoff"),
        ):
            with self.subTest(slots=slots, ticks=ticks):
                metrics, records = self.play(slots, ticks)
                self.assertEqual(records[0]["outcome"], outcome)
                self.assertEqual(metrics[1]["turnovers"], int(outcome == "turnover"))
                self.assertEqual(metrics[1]["exits"], int(outcome == "handoff"))
                self.assertEqual(metrics[1]["retentionChances"], int(outcome in ("turnover", "loose")))
                self.assertEqual(metrics[1]["retained"], 0)
        self.h[60, 6, :2] = 1, 0.1
        self.assertEqual(self.ending([1, -1, 2], [50, 100, 20]), "loose")

    def test_goals_and_shots_end_a_carry(self):
        shot = dict(event="release", tick=60, actor=1, toward=True)
        self.assertEqual(self.ending([1], [50], [shot]), "shot")
        for change in (dict(toward=False), dict(actor=2), dict(tick=100), dict(event="transfer")):
            with self.subTest(**change):
                self.assertEqual(self.ending([1], [50], [dict(shot, **change)]), "loose")
        self.h[55, 6, :2] = 1, 0.1
        self.assertEqual(self.ending([1], [50], [shot]), "loose")
        self.raw[399, 11] = 1
        for slot, outcome in ((1, "goal"), (6, "loose")):
            self.assertEqual(self.ending([-1, slot], [250, 50]), outcome)

    def test_one_second_hold(self):
        """A spell of 100 ticks, with the puck in control for 60 of them."""
        for ticks, held in (([99], 0), ([100], 1), ([20, 20, 20, 21, 19], 0), ([20, 20, 20, 20, 20], 1)):
            with self.subTest(ticks=ticks):
                row = self.play([1, -1, 1, -1, 1][: len(ticks)], ticks)[0][1]
                self.assertEqual((row["carries"], row["retentionChances"]), (1, 1))
                self.assertEqual((row["retained"], row["longestTicks"]), (held, sum(ticks)))
        for speed, moving in ((3.9, 0), (4.1, 100)):
            self.b[:, 1, 11] = speed
            self.assertEqual(self.play([1], [100])[0][1]["movingTicks"], moving)

    def test_pressure(self):
        """An opposing blade within 1.25 m of the puck or a body within 3 m of the carrier."""

        def pressed(slot, blade=9.0, body=9.0, since=0):
            self.b = rink(400)[1]
            reach(self.b, 1, self.p)
            other = self.b[since:, slot]
            other[:, 22:25] = self.b[since:, 1, 22:25] + np.array([blade, 0, 0], "f")
            other[:, 4:7] = self.b[since:, 1, 4:7] + np.array([body, 0, 0], "f")
            row = self.play([1], [120])[0][1]
            return [row["pressure" + k] for k in ("Ticks", "Chances", "Retained")]

        for near, far in ((dict(blade=1.2), dict(blade=1.3)), (dict(body=2.9), dict(body=3.1))):
            with self.subTest(**near):
                self.assertEqual(pressed(6, **near), [120, 1, 1])
                self.assertEqual(pressed(9, **near), [120, 1, 1])
                self.assertEqual(pressed(2, **near), [0, 0, 0])
                self.assertEqual(pressed(6, **far), [0, 0, 0])
        # A chance to hold under pressure needs the rival there in the first eight ticks.
        self.assertEqual(pressed(6, body=1.0, since=7), [113, 1, 1])
        self.assertEqual(pressed(6, body=1.0, since=8), [112, 0, 0])
        # Empty slots of a small format sit at centre ice. They press nobody.
        self.p[:, 0] = 0
        reach(self.b, 1, self.p)
        self.b[:, 5:] = 0
        self.assertEqual(self.play([1], [120])[0][1]["pressureTicks"], 0)

    def test_blade_moves_need_the_puck(self):
        def moves(points, body=0.0, puck=1.0, events=()):
            """Sweep the blade between points, 20 ticks each. The carry ends 5 ticks later."""
            path = np.interp(np.arange(400), 20 * np.arange(len(points)), points)
            self.raw, self.b, self.h = rink(400)
            reach(self.b, 1, self.raw[:, 4:10])
            self.b[:, 1, 22] += path
            self.b[:, 1, 4] += body * path
            self.raw[:, 4] += puck * path
            metrics, records = self.play([1], [20 * len(points) - 15], events)
            row = [metrics[1][k] for k in ("moves", "keptMoves", "longestSequence")]
            return row, [e["tick"] for e in records if e["event"] == "handle"]

        # Six sweeps of 0.55 m. The carry ends too soon after the last two to keep them.
        zigzag = [0, 0.55] * 3 + [0]
        self.assertEqual(moves(zigzag), ([6, 4, 4], [17, 40, 57, 80, 97, 120]))
        self.assertEqual(moves(zigzag, puck=0.0)[0], [0, 0, 0])
        self.assertEqual(moves(zigzag, body=1.0)[0], [0, 0, 0])
        # A shot leaves those two out.
        shot = dict(event="release", tick=125, actor=1)
        self.assertEqual(moves(zigzag, events=[shot]), ([4, 4, 4], [17, 40, 57, 80]))
        # One long sweep is one move.
        self.assertEqual(moves([0, 0.64, 1.28, 1.92, 1.92, 1.92]), ([1, 1, 1], [15]))
