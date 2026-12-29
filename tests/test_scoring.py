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


def shift(turned=False):
    """Slot 6 loses the puck. Slot 0 holds it for a second and passes 4 m. Slot 1 scores from 12 m.

    Turned plays the same shift with the teams and the ends swapped.
    """
    from phl_brains.ctu.protocol import Frame, timing

    raw, b, h = rink(300)
    p = raw[:, 4:10]
    p[:, 0] = np.interp(np.arange(300), [119, 159], [-2.5, 1.5])
    p[:, 2] = 28
    p[119:159, 3] = 10
    p[237:, 2] += 0.2 * np.arange(63)
    p[237:, 5] = 20
    raw[299, 11] = 1
    reach(b, 6, p[:1], 0.5)
    reach(b, 0, p[:1])
    reach(b, 1, p[159:160])
    # Forehand touches, then backhand touches. One of them lasts two ticks.
    for i, face, ticks in (
        (6, 5, [0]),
        (0, 5, [10, 20, 40, 41, 60, 80, 100, 119]),
        (1, 4, [159, 180, 200, 220, 237]),
    ):
        h[ticks, i, 0] = h[ticks, i, face] = 1
        h[ticks, i, 1] = 0.2
    # Slot 5 sprints into the boards behind the net.
    b[50:70, 5, 19] = h[70:73, 5, 2] = h[71:73, 5, 3] = 1
    if turned:
        raw[:, [4, 6, 7, 9, 11]] *= -1
        b, h = np.roll(b, 5, 1), np.roll(h, 5, 1)
        b[:, :, [0, 4, 6, 22, 24]] *= -1
        b[:, :, 7:11] = b[:, :, 25:29] = 0, 1, 0, 0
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


def story(events):
    return [(e["event"], e["tick"], e["actor"], e.get("outcome") or e.get("result")) for e in events]


@unittest.skipUnless(np is not None, "Optional NumPy checks for 100 Hz scoring")
class Shifts(unittest.TestCase):
    def setUp(self):
        from phl_brains.ctu import score

        self.measure = score.measure

    def test_whole_shift(self):
        metrics, events = self.measure(*shift())
        loser = dict(contacts=1, forehandTicks=1, controlTicks=10, carries=1, longestTicks=10)
        loser |= dict(retentionChances=1, turnovers=1, pressureTicks=10, pressureChances=1)
        passer = dict(contacts=7, forehandTicks=8, controlTicks=109, carries=1, longestTicks=109)
        passer |= dict(retentionChances=1, retained=1, exits=1, transfers=1)
        passer |= dict(pressureTicks=109, pressureChances=1, pressureRetained=1)
        shooter = dict(contacts=5, backhandTicks=5, controlTicks=78, carries=1, longestTicks=78, exits=1)
        shooter |= dict(releases=1, toward=1, distant=1, shots=1, targets=1, placed=1, longTargets=1)
        checker = dict(sprintTicks=20, wallTicks=3, netTicks=2)
        counted = [{k: v for k, v in row.items() if v} for row in metrics]
        self.assertEqual(counted, [passer, shooter, {}, {}, {}, checker, loser, {}, {}, {}])
        self.assertEqual(
            story(events),
            [
                ("carry", 0, 6, "turnover"),
                ("carry", 10, 0, "handoff"),
                ("transfer", 159, 0, None),
                ("carry", 159, 1, "shot"),
                ("release", 237, 1, None),
                ("shot", 237, 1, "goal"),
            ],
        )

    def test_both_teams_are_scored_alike(self):
        metrics, events = self.measure(*shift())
        turned, others = self.measure(*shift(turned=True))
        self.assertEqual(turned, metrics[5:] + metrics[:5])
        self.assertEqual(story(others), story(dict(e, actor=(e["actor"] + 5) % 10) for e in events))

    def test_both_clocks_must_agree(self):
        frames, raw = shift()
        for a, b in ((frames, raw[:-1]), (frames[:-1], raw), (frames, raw * np.nan)):
            with self.assertRaisesRegex(ValueError, "clock mismatch"):
                self.measure(a, b)
        raw[0, 19 + 50] = 1  # A contact count cannot fall within a 30 Hz step.
        with self.assertRaisesRegex(ValueError, "Negative"):
            self.measure(frames, raw)
        frames[5].f[4] += 0.01
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            self.measure(frames, raw)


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
        self.h[10, 1, :2] = 1, 0.0031
        self.assertEqual(self.control(), [(10, 41, 1)])
        self.h[30, 1, :2] = 1, 0.0031
        self.assertEqual(self.control(), [(10, 60, 1)])
        self.h[:, 1, 1] = 0.0029
        self.assertEqual(self.control(), [])

    def test_the_next_contact_decides(self):
        reach(self.b, 6, self.p, 0.5)
        reach(self.b, 9, self.p, 0.5)
        blade, body, pads = 0, 6, 7
        lost = [(10, 20, 1)]
        for hits, expected in (
            ([(6, blade, 0.1)], [(10, 20, 1), (20, 51, 6)]),
            ([(6, blade, 0.002)], [(10, 41, 1)]),  # Too light to matter.
            ([(1, blade, 0.1), (6, blade, 0.1)], lost),
            ([(6, blade, 0.1), (9, pads, 0)], lost),
            ([(9, blade, 0.1)], lost),
            ([(9, pads, 0)], lost),
            ([(1, body, 0)], lost),
        ):
            self.h[:] = 0
            self.h[10, 1, :2] = 1, 0.1
            for i, part, impulse in hits:
                self.h[20, i, [part, 1]] = 1, impulse
            with self.subTest(hits=hits):
                self.assertEqual(self.control(), expected)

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

    def test_team_transfers(self):
        def passes(gap=50, metres=2.1, to=2, touch=None):
            raw, b, h = rink(300)
            raw[10:, 4] += metres
            if touch:
                h[touch] = 1
            owner = np.repeat([1, -1, to, -1], [10, gap, 10, 280 - gap])
            events = self.score.transfers(raw[:, 4:10], b, h, owner)
            return [(e["tick"], e["actor"], e["receiver"]) for e in events]

        self.assertEqual(passes(), [(60, 1, 2)])
        self.assertEqual(passes(gap=199), [(209, 1, 2)])
        self.assertEqual(passes(touch=(30, 3, 0)), [(60, 1, 2)])
        for change in (
            dict(gap=200),
            dict(metres=1.9),
            dict(to=1),
            dict(to=6),
            dict(touch=(30, 6, 0)),
            dict(touch=(30, 9, 7)),
        ):
            with self.subTest(**change):
                self.assertEqual(passes(**change), [])


@unittest.skipUnless(np is not None, "Optional NumPy checks for 100 Hz scoring")
class Shots(unittest.TestCase):
    def shoot(self, slot, speed=15.0, drift=0.0, z=31.0, pace=0.0, push=0.2, follow=False, touch=None):
        """The puck leaves the blade at tick 20. Blue plays the other way."""
        raw, b, h = rink(40)
        p, side = raw[:, 4:10], 1 if slot < 5 else -1
        p[:, 0] = 0
        p[:, 2] = side * z
        p[:, 5] = b[:, slot, 13] = side * pace
        reach(b, slot, p)
        p[20:, 3] = drift
        p[20:, 5] = side * speed
        p[20:, [0, 2]] += 0.01 * np.arange(20)[:, None] * p[20:, [3, 5]]
        if follow:
            reach(b, slot, p)
        h[19:21, slot, 0] = 1
        h[19:21, slot, 1] = push / 2
        if touch:
            h[touch] = 1
        return raw, b, h

    def releases(self, *args, **kwargs):
        from phl_brains.ctu import score
        from phl_brains.ctu.protocol import Frame

        raw, b, h = self.shoot(*args, **kwargs)
        return score.shots(Frame(raw[0, :12], raw[0, 12:19], b[0], None), raw, b, h)

    def test_hard_release_speed_floor(self):
        def found(*args, **kwargs):
            return [(e["tick"], e["actor"]) for e in self.releases(*args, **kwargs)]

        for slot in (1, 6):
            hard = [(20, slot)]
            self.assertEqual(found(slot, 13.9), [])
            self.assertEqual(found(slot, 14.1), hard)
            # It has to beat the skater's own speed, leave the blade and stay free for 80 ms.
            self.assertEqual(found(slot, 14.1, pace=11.2), [])
            self.assertEqual(found(slot, 14.1, pace=10.8), hard)
            self.assertEqual(found(slot, push=0.1), [])
            self.assertEqual(found(slot, follow=True), [])
            for part in (0, 1, 6, 7):
                with self.subTest(slot=slot, part=part):
                    self.assertEqual(found(slot, touch=(20, 2, part)), [])
                    self.assertEqual(found(slot, touch=(28, 2, part)), [])
                    self.assertEqual(found(slot, touch=(29, 2, part)), hard)
            self.assertEqual(found(slot, touch=(25, slot, 1)), [(25, slot)])
            self.assertEqual(found(slot, touch=(35, slot, 1)), hard)  # Too late in the shift to tell.
        self.assertEqual(found(4), [])  # A goalie clears the puck.

    def test_release_toward_the_net(self):
        """On course within 2 m of the middle, in under 3.15 s, from 1.8 m or more. Distant means 8 m."""
        for slot in (1, 6):
            for change, toward, distant in (
                (dict(), True, True),
                (dict(z=32), True, False),
                (dict(z=38), False, False),
                (dict(z=-6), True, True),
                (dict(z=-8), False, False),
                (dict(drift=3.3), True, True),
                (dict(drift=3.5), False, False),
                (dict(drift=-3.5), False, False),
                (dict(speed=-15), False, False),
            ):
                with self.subTest(slot=slot, **change):
                    (event,) = self.releases(slot, **change)
                    self.assertEqual((event["toward"], event["distant"]), (toward, distant))

    def test_shots_on_target(self):
        """A shot counts if it reaches the box or if the goalie alone stops it on the way in."""
        from phl_brains.ctu import finish

        def shots(slot, speed=30, z=36, **change):
            events = finish.attempts(*self.shoot(slot, speed, z=z, **change))
            return [(e["result"], e["onTarget"]) for e in events]

        for slot, goalie, rival in ((1, 9, 6), (6, 4, 1)):
            for change, *expected in (
                (dict(), ("plane", True)),
                (dict(drift=13), ("wide", False)),
                (dict(touch=(32, goalie, 7)), ("keeper", True)),
                (dict(touch=(32, goalie, 7), drift=13), ("keeper", False)),
                (dict(touch=(32, goalie, 7), z=30), ("blocked", False)),  # More than 6 m out.
                (dict(touch=(32, rival, 6)), ("blocked", False)),
                (dict(touch=(32, [goalie, rival], 7)), ("blocked", False)),
                (dict(speed=9.1), ("timeout", False)),
                # None of these is a shot.
                (dict(speed=8.9),),
                (dict(speed=-30),),
                (dict(drift=40),),
                (dict(pace=28),),
                (dict(push=0.1),),
                (dict(follow=True),),
                (dict(touch=(20, rival, 0)),),
                (dict(touch=(21, rival, 0)),),
            ):
                with self.subTest(slot=slot, **change):
                    self.assertEqual(shots(slot, **change), expected)
            self.assertEqual(shots(goalie), [])


@unittest.skipUnless(np is not None, "Optional NumPy checks for 100 Hz scoring")
class Carries(unittest.TestCase):
    def setUp(self):
        from phl_brains.ctu import possession

        self.possession = possession
        self.reset()

    def reset(self, n=400):
        """Slot 1 has a still puck on the blade. The others are far away."""
        self.raw, self.b, self.h = rink(n)
        self.p = self.raw[:, 4:10]
        reach(self.b, 1, self.p)

    def play(self, slots, ticks, events=()):
        """Score a list of owners, each for a number of ticks. The puck is free after that."""
        owner = np.repeat([*slots, -1], [*ticks, len(self.raw) - sum(ticks)])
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
        self.assertEqual(runs([1, -1, 1], [7, 1, 8]), [(8, 16, 1)])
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
        keys = "turnovers", "exits", "retentionChances", "retained"
        counts = dict(turnover=[1, 0, 1, 0], handoff=[0, 1, 0, 0], loose=[0, 0, 1, 0], cutoff=[0, 0, 0, 0])
        for i, mate, rival in ((1, 2, 5), (5, 6, 1)):
            for slots, ticks, outcome in (
                ([i, -1, rival], [50, 199, 20], "turnover"),
                ([i, -1, rival], [50, 200, 20], "loose"),
                ([i, -1, rival], [50, 100, 7], "loose"),
                ([i, -1, mate], [50, 199, 20], "handoff"),
                ([-1, i, -1, i], [250, 50, 50, 50], "loose"),
                ([i], [50], "loose"),
                ([-1, i], [150, 50], "loose"),
                ([-1, i], [151, 50], "cutoff"),
            ):
                with self.subTest(slots=slots, ticks=ticks):
                    metrics, records = self.play(slots, ticks)
                    self.assertEqual(records[0]["outcome"], outcome)
                    self.assertEqual([metrics[i][k] for k in keys], counts[outcome])
            for part in (0, 6, 7):  # A rival's blade, body or pads touch the pass.
                self.h[:] = 0
                self.h[60, rival, [1, part]] = 1
                self.assertEqual(self.ending([i, -1, mate], [50, 100, 20]), "loose")
            self.h[:] = 0

    def test_goals_and_shots_end_a_carry(self):
        shot = dict(event="release", tick=60, actor=1, toward=True)
        self.assertEqual(self.ending([1], [50], [shot]), "shot")
        for change in (dict(toward=False), dict(actor=2), dict(tick=100), dict(event="transfer")):
            with self.subTest(**change):
                self.assertEqual(self.ending([1], [50], [dict(shot, **change)]), "loose")
        for slot in (0, 6):  # Someone else got there first.
            self.h[:] = 0
            self.h[55, slot, :2] = 1
            self.assertEqual(self.ending([1], [50], [shot]), "loose")
        self.h[:] = 0
        self.b[55, 1, 22] += 1.8  # The puck got away before the shot.
        self.assertEqual(self.ending([1], [50], [shot]), "loose")
        for goal, scorer, rival in ((1, 1, 6), (-1, 6, 1)):
            self.raw[399, 11] = goal
            self.assertEqual(self.ending([-1, scorer], [250, 50]), "goal")
            self.assertEqual(self.ending([-1, rival], [250, 50]), "loose")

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

        def pressed(slot, blade=9.0, body=9.0, since=0, ticks=120):
            self.reset()
            other = self.b[since:, slot]
            other[:, 22:25] = self.b[since:, 1, 22:25] + np.array([blade, 0, 0], "f")
            other[:, 4:7] = self.b[since:, 1, 4:7] + np.array([body, 0, 0], "f")
            row = self.play([1], [ticks])[0][1]
            return [row["pressure" + k] for k in ("Ticks", "Chances", "Retained")]

        for near, far in ((dict(blade=1.2), dict(blade=1.3)), (dict(body=2.9), dict(body=3.1))):
            with self.subTest(**near):
                self.assertEqual(pressed(6, **near), [120, 1, 1])
                self.assertEqual(pressed(9, **near), [120, 1, 1])
                self.assertEqual(pressed(2, **near), [0, 0, 0])
                self.assertEqual(pressed(6, **far), [0, 0, 0])
        self.assertEqual(pressed(6, body=1.0, ticks=99), [99, 1, 0])
        # A chance to hold under pressure needs the rival there in the first eight ticks.
        self.assertEqual(pressed(6, body=1.0, since=7), [113, 1, 1])
        self.assertEqual(pressed(6, body=1.0, since=8), [112, 0, 0])
        # Empty slots of a small format sit at centre ice. They press nobody.
        self.p[:, 0] = 0
        reach(self.b, 1, self.p)
        self.b[:, 5:] = 0
        self.assertEqual(self.play([1], [120])[0][1]["pressureTicks"], 0)

    def test_blade_moves_need_the_puck(self):
        def moves(points, body=0.0, puck=1.0, rival=400, spell=([1], [125]), events=(), n=400):
            """Sweep the blade between points, 20 ticks each. An opponent comes close at tick `rival`."""
            self.reset(n)
            path = np.interp(np.arange(n), 20 * np.arange(len(points)), points)
            self.b[:, 1, 22] += path
            self.b[:, 1, 4] += body * path
            self.p[:, 0] += puck * path
            reach(self.b[rival:], 6, self.p[rival:], 1)
            metrics, records = self.play(*spell, events)
            keys = "moves", "keptMoves", "longestSequence", "pressuredMoves", "keptPressuredMoves"
            return [metrics[1][k] for k in keys], [e["tick"] for e in records if e["event"] == "handle"]

        # Six sweeps of 0.55 m. The carry ends too soon after the last two to keep them.
        zigzag = [0, 0.55] * 3 + [0]
        self.assertEqual(moves(zigzag), ([6, 4, 4, 0, 0], [17, 40, 57, 80, 97, 120]))
        self.assertEqual(moves(zigzag, rival=70)[0], [6, 4, 4, 3, 1])
        self.assertEqual(moves(zigzag, puck=0.0)[0], [0] * 5)
        self.assertEqual(moves(zigzag, body=1.0)[0], [0] * 5)
        # A shot or the end of the shift leaves those two out.
        shot = dict(event="release", tick=125, actor=1)
        for change in (dict(events=[shot]), dict(n=125)):
            self.assertEqual(moves(zigzag, **change), ([4, 4, 4, 0, 0], [17, 40, 57, 80]))
        # One long sweep is one move. A slow one is none.
        self.assertEqual(moves([0, 0.64, 1.28, 1.92, 1.92, 1.92]), ([1, 1, 1, 0, 0], [15]))
        self.assertEqual(moves(np.linspace(0, 0.55, 6))[0], [0] * 5)
        # It counts once the puck is back in control.
        self.assertEqual(moves([0, 0.64, 0.64], spell=([1, -1, 1], [10, 20, 40])), ([1, 1, 1, 0, 0], [30]))
        # To keep it, control the puck for 15 of the next 30 ticks.
        for lost, kept in ((15, 1), (16, 0)):
            spell = [1, -1, 1], [16, lost, 40]
            self.assertEqual(moves([0, 0.64, 0.64], spell=spell), ([1, kept, kept, 0, 0], [15]))
