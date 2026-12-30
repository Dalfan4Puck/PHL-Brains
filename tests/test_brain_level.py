"""The house player in every seat and somebody else for a moment: the switch, the dice, and what came of it."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None


def weights():
    from phl_brains.ctu import assets
    try:
        return assets.weights(None)
    except ValueError:
        return None


def rink(puck=(0, 0), speed=(0, 0), roles=(1, 2, 0, 0, 3, 1, 2, 0, 0, 3)):
    """One moment, 2 against 2. Our men stand 4 and 8 m from the middle, theirs 5 and 9 m on the other side, the goalies in their nets."""
    p, body, flag = np.zeros(6), np.zeros((10, 13)), np.zeros((10, 7))
    p[[0, 2]], p[[3, 5]] = puck, speed
    for i, at in {0: (0, -4), 1: (0, -8), 5: (0, 5), 6: (0, 9), 4: (0, -40), 9: (0, 40)}.items():
        body[i, :2] = at
        body[i, 7:10] = at[0], 0, at[1]
    return p, body, flag, np.array(roles)


def ice():
    """Is there a fast rink here? It needs a C++ compiler or a graphics card."""
    from research.brain.rink import Rink
    try:
        Rink(1)
    except RuntimeError:
        return False
    return True


def holds(body, puck, i):
    body[i, 7:10] = puck[0], 0, puck[2]


@unittest.skipUnless(np, "needs NumPy")
class TheDice(unittest.TestCase):
    def dice(self, *moments, odds=(0, 1, 0, 0, 0), side=0, **more):
        from research.brain import level
        d, (p, body, flag, roles) = level.Dice(odds, 1, **more), rink()
        d.begin(side, roles, (np.repeat(p[None], 15, 0), np.repeat(body[None], 15, 0), np.repeat(flag[None], 15, 0)))
        return d, p, body, flag

    def go(self, d, n, p, body, flag, **more):
        return d.decide(n, p, body, flag, body, flag, **more)

    def test_the_nearest_man_goes_until_he_has_had_it_for_a_third_of_a_second(self):
        d, p, body, flag = self.dice()
        self.assertEqual(self.go(d, 0, p, body, flag), (0, "link"))
        holds(body, p, 0)
        said = [self.go(d, n, p, body, flag) for n in range(1, 12)]
        self.assertEqual(said, [(0, "link")] * 8 + [None] * 3)
        self.assertEqual((d.notes[0]["why"], d.notes[0]["end"], len(d.notes)), ("his", 9, 1))

    def test_a_rival_or_a_mate_who_has_it_ends_the_moment(self):
        for man, why in ((5, "rival"), (1, "mate")):
            d, p, body, flag = self.dice()
            self.go(d, 0, p, body, flag)
            holds(body, p, man)
            self.assertEqual([self.go(d, n, p, body, flag) for n in range(1, 7)], [(0, "link")] * 4 + [None] * 2)
            self.assertEqual(d.notes[0]["why"], why)

    def test_nobody_changes_in_the_middle_of_a_swing(self):
        d, p, body, flag = self.dice()
        self.go(d, 0, p, body, flag)
        holds(body, p, 0)
        said = [self.go(d, n, p, body, flag, bound=lambda seat, name: n < 15) for n in range(1, 18)]
        self.assertEqual(said, [(0, "link")] * 14 + [None] * 3)
        self.assertEqual((d.notes[0]["end"], d.notes[0]["back"]), (9, 15))

    def test_a_mate_who_is_clearly_nearer_takes_over(self):
        d, p, body, flag = self.dice()
        self.go(d, 0, p, body, flag)
        body[1, :2] = 0, -1
        self.assertEqual([self.go(d, n, p, body, flag) for n in range(1, 5)], [(0, "link")] * 2 + [(1, "link")] * 2)
        self.assertEqual(d.notes[0]["seats"], [[0, 0], [3, 1]])

    def test_no_die_when_the_puck_is_not_loose(self):
        for change in ("held", "fast", "high", "goalie", "pass", "far"):
            d, p, body, flag = self.dice()
            busy = np.zeros(10, int)
            if change == "held":
                holds(body, p, 5)
            if change == "fast":
                p[3] = 12
            if change == "high":
                p[1] = 1.5
            if change == "goalie":
                body[4, :2] = 0, -1
            if change == "pass":
                busy[1] = 3
            if change == "far":
                body[[0, 1], 1] = -20, -25
            self.assertIsNone(self.go(d, 0, p, body, flag, busy=busy), change)
            self.assertEqual(d.notes, [])

    def test_a_team_sees_the_others_late_and_moves_them_on(self):
        from research.brain import level
        p, body, flag, roles = rink()
        late = body.copy()
        body[[0, 5], 0], late[[0, 5], 0] = 3, 1                 # both have moved from 1 to 3 m
        late[[0, 5], 2] = 5                                     # at 5 m a second, so 1.5 m after 0.1 s
        eyes = level.Eyes(0, roles).look(p, body, flag, late, flag)
        self.assertEqual((eyes.at[0, 0], eyes.at[5, 0]), (3, 1.5))

    def test_the_same_seed_throws_the_same_and_the_odds_are_kept(self):
        from research.brain import level
        who = []
        for seed in range(400):
            d, p, body, flag = self.dice(odds=level.ODDS)
            d.dice = np.random.default_rng([seed, 0])
            who.append(self.go(d, 0, p, body, flag)[1])
        again = level.Dice(level.ODDS, [7, 0])
        self.assertEqual(level.BOX[again.dice.choice(5, p=again.odds)], who[7])
        for name, p in zip(level.BOX, level.ODDS):
            self.assertAlmostEqual(who.count(name) / 400, p, delta=.08)

    def test_a_second_die_says_who_plays_on_with_the_puck(self):
        d, p, body, flag = self.dice(odds=(1, 0, 0, 0, 0), stay=(0, 1, 0, 0, 0))
        self.assertEqual(self.go(d, 0, p, body, flag), (0, "house"))
        holds(body, p, 0)
        said = [self.go(d, n, p, body, flag, busy=np.zeros(10, int)) for n in range(1, 13)]
        self.assertEqual(said, [(0, "house")] * 8 + [(0, "link")] * 4)
        self.assertEqual([(q["kind"], q["n"], q["why"], q["back"]) for q in d.notes], [("loose", 0, "his", 9), ("his", 9, "", -1)])
        p[2] += 6                                               # he has shot it. Nobody has it, and it is far from his blade
        p[5] = 20
        said = [self.go(d, n, p, body, flag) for n in range(13, 25)]
        self.assertEqual(said, [(0, "link")] * 9 + [None] * 3)
        self.assertEqual((d.notes[1]["why"], len(d.notes)), ("lost", 2))

    def test_the_second_die_waits_for_the_end_of_a_swing_and_is_thrown_once(self):
        d, p, body, flag = self.dice(odds=(0, 1, 0, 0, 0), stay=(1, 0, 0, 0, 0))
        self.go(d, 0, p, body, flag)
        holds(body, p, 0)
        said = [self.go(d, n, p, body, flag, bound=lambda seat, name: name == "link" and n < 15) for n in range(1, 18)]
        self.assertEqual(said, [(0, "link")] * 14 + [(0, "house")] * 3)     # Link is in a shot, so he keeps the seat
        self.assertEqual([(q["kind"], q["n"]) for q in d.notes], [("loose", 0), ("his", 15)])
        d, p, body, flag = self.dice(odds=(1, 0, 0, 0, 0), stay=(0, 1, 0, 0, 0))
        self.go(d, 0, p, body, flag)
        holds(body, p, 0)
        busy = np.zeros(10, int)
        busy[0] = 6                                             # the house player has begun a shot himself
        self.assertEqual([self.go(d, n, p, body, flag, busy=busy) for n in range(1, 13)], [(0, "house")] * 8 + [None] * 4)

    def test_a_network_may_choose_the_odds(self):
        d, p, body, flag = self.dice(choose=lambda eyes, seat, busy: (0, 0, float(seat == 0), float(seat != 0), 0))
        self.assertEqual(self.go(d, 0, p, body, flag), (0, "pickup"))
        self.assertEqual(d.notes[0]["odds"], [0, 0, 1, 0, 0])


@unittest.skipUnless(np, "needs NumPy")
class WhatCameOfIt(unittest.TestCase):
    def shift(self, T=200, goal=0, holder=((40, 80, 0),), hit=True, **die):
        """The puck lies in the middle, and from decision a to b man i has it."""
        from research.brain import level
        p, body, flag, roles = rink()
        s = dict(puck=np.repeat(p[None], T + 1, 0), body=np.repeat(body[None], T + 1, 0), flag=np.repeat(flag[None], T + 1, 0), roles=roles, who=np.zeros((T, 10), "i1"), hit=np.zeros((T, 10)))
        for a, b, i in holder:
            s["body"][a + 1:b + 1, i, 7:10] = 0
            s["hit"][a, i] = hit
        die = dict(dict(n=30, side=0, seat=0, who="link", odds=list(level.ODDS), why="his", reach=3., rival=4., speed=1.), **die)
        return next(level.came(dict(dice=[die], goal=goal, game=True, shift=1, lineup="2v2", start="x"), s))

    def test_whose_puck_it_was(self):
        r = self.shift()
        self.assertEqual((r["one"], r["two"], r["puck"], r["ours"], r["theirs"]), (1, 1, 1, 2, 2))
        r = self.shift(side=1)
        self.assertEqual((r["one"], r["puck"]), (-1, -1))
        r = self.shift(holder=((40, 60, 0), (75, 110, 6)))
        self.assertEqual((r["one"], r["two"], r["puck"]), (1, 1, -1))       # won, and lost again
        self.assertEqual(self.shift(holder=((70, 110, 0),))["one"], 0)

    def test_who_has_it_at_three_seconds_and_for_how_long(self):
        r = self.shift()                                                    # the last to get it, but he has lost it long before
        self.assertEqual((r["puck"], r["blade"]), (1, 0))
        self.assertAlmostEqual(r["held"], 40 / 30)
        r = self.shift(holder=((40, 60, 0), (75, 130, 6)))
        self.assertEqual((r["puck"], r["blade"]), (-1, -1))
        self.assertAlmostEqual(r["held"], (20 - 45) / 30)
        for end, blade in ((119, 0), (120, 1)):                             # the last decision of the three seconds is number 119
            self.assertEqual(self.shift(holder=((40, end, 0),))["blade"], blade, end)
        r = self.shift(T=100, goal=-1)                                      # after a goal the rest belongs to those who scored
        self.assertEqual(r["blade"], -1)
        self.assertAlmostEqual(r["held"], (40 - 20) / 30)
        r = self.shift(T=100)
        self.assertEqual((r["blade"], r["held"]), (None, None))

    def test_a_man_who_simply_keeps_the_puck_has_it(self):
        for holder, loose, his in ((((10, 150, 0),), 0, 1), (((10, 50, 0),), 0, 1), (((10, 50, 0), (60, 90, 6)), -1, -1), (((5, 20, 0),), 0, 0)):
            self.assertEqual([self.shift(holder=holder, kind=kind)["puck"] for kind in ("loose", "his")], [loose, his], holder)

    def test_the_pickup_is_there_when_control_and_the_hit_are_both_there(self):
        from research.brain import level
        for hit, one, two in ((30, 1, 1), (62, 0, 1), (100, 0, 0)):         # control from 40 on. Decision of the die: 30
            (p, body, flag, roles), T = rink(), 200
            s = dict(puck=np.repeat(p[None], T + 1, 0), body=np.repeat(body[None], T + 1, 0), flag=np.repeat(flag[None], T + 1, 0), roles=roles, who=np.zeros((T, 10), "i1"), hit=np.zeros((T, 10)))
            s["body"][41:81, 0, 7:10], s["hit"][hit, 0] = 0, 1
            die = dict(n=30, side=0, seat=0, who="link", odds=list(level.ODDS), why="his", reach=3., rival=4., speed=1.)
            r = next(level.came(dict(dice=[die], goal=0, game=True, shift=1, lineup="2v2", start="x"), s))
            self.assertEqual((r["one"], r["two"]), (one, two), hit)

    def test_control_without_a_hit_of_the_blade_is_no_pickup(self):
        r = self.shift(hit=False)
        self.assertEqual((r["one"], r["puck"]), (0, 1))

    def test_who_has_the_puck_half_a_second_after_his_first_hit(self):
        for holder, kept in ((((40, 80, 0),), 1), (((40, 50, 0),), 0), (((40, 50, 0), (52, 90, 6)), -1), (((40, 50, 1),), None), (((10, 80, 0),), None)):
            self.assertEqual(self.shift(holder=holder)["kept"], kept, holder)
        self.assertEqual(self.shift(holder=((40, 80, 1),), seats=[[30, 0], [35, 1]])["kept"], 1)       # his mate has taken over
        self.assertIsNone(self.shift(holder=((40, 80, 0),), seats=[[30, 0], [35, 1]])["kept"])
        self.assertIsNone(self.shift(end=39)["kept"])                       # the moment was over before
        self.assertIsNone(self.shift(T=50)["kept"])
        self.assertEqual(self.shift(T=50, goal=1)["kept"], 1)

    def test_a_goal_counts_for_those_who_scored_and_a_cut_moment_for_nobody(self):
        r = self.shift(T=100, goal=-1)
        self.assertEqual((r["puck"], r["goal"]), (-1, -1))
        r = self.shift(T=100, goal=0)
        self.assertEqual((r["one"], r["two"], r["puck"], r["chance"], r["goal"]), (1, 1, None, None, None))

    def test_the_difference_between_two_players(self):
        from research.brain import level
        table = [dict(shift=k % 40, who="link" if k % 2 else "house", odds=list(level.ODDS), one=1 if k % 2 or k % 4 else 0) for k in range(400)]
        r = level.against(table, "link", "one")
        self.assertAlmostEqual(r["his"], 1)
        self.assertAlmostEqual(r["house"], .5)
        self.assertLess(r["low"], .5)
        self.assertGreater(r["high"], .5)
        self.assertIsNone(level.against(table, "pickup", "one"))
        self.assertAlmostEqual(level.against(table, "house", "one", base="link")["more"], -.5)


@unittest.skipUnless(np, "needs NumPy")
class TheChooser(unittest.TestCase):
    def moment(self, seed=0):
        r = np.random.default_rng(seed)
        p, body, flag, roles = rink()
        p[:] = r.normal(size=6) * (8, 0, 15, 3, 0, 4)
        body[:, :4], body[:, 7:13] = r.normal(size=(10, 4)) * (8, 15, 3, 3), r.normal(size=(10, 6))
        body[:, [7, 9]] += body[:, :2]
        return p, body, flag, roles

    def test_both_teams_see_the_same_moment_in_the_same_way(self):
        from research.brain import level
        for seed in range(5):
            p, body, flag, roles = self.moment(seed)
            turned, people = p * (-1, 1, -1, -1, 1, -1), np.roll(body, 5, 0)
            people[:, [0, 1, 2, 3, 7, 9, 10, 12]] *= -1
            red, blue = level.Eyes(0, roles).look(p, body, flag, body, flag), level.Eyes(1, roles).look(turned, people, flag, people, flag)
            i = red.nearest()
            self.assertEqual(blue.nearest(), i + 5)
            busy = np.arange(10) % 5
            a, b = level.situation(red, i, busy), level.situation(blue, i + 5, busy)
            np.testing.assert_allclose(a, b, atol=1e-6)
            self.assertEqual(len(a), len(level.SEES))

    def test_danger_is_the_danger_of_the_page(self):
        from research.brain import level
        from research.danger.danger import chance
        roles = np.array([1, 2, 2, 1, 3] * 2)
        for seed in range(5):
            p, body, *_ = self.moment(seed)
            film = lambda back: [v * 100 for v in np.r_[p[:3] - back * np.r_[p[3], p[4], p[5]] / 30, np.c_[body[:, :2] - back * body[:, 2:4] / 30, body[:, [7, 9]]].ravel()]]
            for side in (0, 1):
                self.assertAlmostEqual(level.danger(p[None], body[None], roles, side)[0], chance(film(1), film(0), 1 - 2 * side), places=9)

    def test_a_saved_network_throws_the_same_dice(self):
        from research.brain import level
        r = np.random.default_rng(0)
        c = level.Chooser([[r.normal(size=(16, 3)), r.normal(size=3), r.normal(size=(3, 2)), r.normal(size=2)] for _ in range(2)], ("link", "pickup"))
        x = r.normal(size=(50, 16))
        with tempfile.TemporaryDirectory() as d:
            c.save(Path(d) / "net.json", note="x")
            again = level.Chooser.load(Path(d) / "net.json")
        np.testing.assert_allclose(again.gain(x)[:, :3], c.gain(x)[:, :3], atol=1e-3)
        self.assertTrue((c.gain(x)[:, 0] == 0).all() and (c.gain(x)[:, 3] == -np.inf).all())
        p, body, flag, roles = rink()
        d = level.Dice(seed=1, choose=c)
        d.begin(0, roles, tuple(np.repeat(q[None], 15, 0) for q in (p, body, flag)))
        said = d.decide(0, p, body, flag, body, flag)
        self.assertEqual(said, (0, level.BOX[int(np.argmax(d.notes[0]["odds"]))]))

    @unittest.skipUnless(torch, "needs PyTorch")
    def test_it_learns_from_dice_when_a_guest_is_better(self):
        from research.brain import level
        r = np.random.default_rng(3)
        x, a = r.normal(size=(1200, 16)), r.choice(3, 1200, p=level.ODDS[:3])
        better = np.where(x[:, 0] > 0, 1., -1.)                 # link is better when the first number is above 0, else worse. The other guest is always worse
        y = .3 * x[:, 1] + r.normal(size=1200) + (a == 1) * better - (a == 2)
        table = [dict(sees=x[i], pay=y[i], shift=i // 12, who=level.BOX[a[i]], odds=list(level.ODDS)) for i in range(1200)]
        c, told = level.learn(table, nets=2, steps=80, stiff=(1.,), folds=3)
        x = r.normal(size=(2000, 16))
        k = c.gain(x).argmax(1)
        self.assertGreater((k == np.where(x[:, 0] > 0, 1, 0)).mean(), .75)
        self.assertGreater(told["network 1"]["low"], 0)
        self.assertLess(told["always pickup"]["high"], 0)


@unittest.skipUnless(np, "needs NumPy")
class TheRun(unittest.TestCase):
    def test_a_stopped_run_goes_on_and_plays_nothing_twice(self):
        from research.brain import level
        played = []

        def leg(where, opening, seconds, red, blue, game):
            played.append(opening.id)
            p, body, flag, roles = rink()
            T, one = 60, SimpleNamespace(his=1, who=np.zeros((60, 10), "i1"), guests={})
            return dict(frames=T, goal=0, roles=roles.tolist(), teams=[dict(gf=0, shots=0, targets=0, transfers=0, controlTicks=0)] * 2), one, None

        sheet = dict(puck=np.zeros((61, 6)), body=np.zeros((61, 10, 13)), flag=np.zeros((61, 10, 7)), roles=rink()[3], who=np.zeros((60, 10), "i1"), hit=np.zeros((60, 10)))
        start = lambda name, j: SimpleNamespace(id=f"{name}-{j}", kind="loose")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(level, "leg", leg), mock.patch.object(level, "sheet", lambda *_: sheet):
            quiet = lambda *_, **__: None
            self.assertEqual(level.play(Path(d), shifts=2, start=start, say=quiet), 2)
            self.assertEqual(level.play(Path(d), shifts=12, start=start, say=quiet), 12)
            self.assertEqual(level.play(Path(d), minutes=0, start=start, say=quiet), 12)
            self.assertEqual(played, ["-".join(map(str, level.plan(k))) for k in range(12)])
            self.assertEqual(played[9], level.CYCLE[0] + "-1")
            self.assertTrue(level.told(Path(d))[0].startswith(Path(d).name))

    def test_a_match_gives_the_switch_to_each_team_from_every_opening(self):
        from research.brain import level
        casts = [level.match(k, lambda *_: level.only("link")) for k in range(2 * 108)]
        self.assertEqual(len({c[:2] for c in casts}), 108)
        for k, (name, j, switches, ours) in enumerate(casts):
            self.assertEqual((name, j), casts[k // 2 * 2][:2])
            self.assertEqual([s is not None for s in switches], [ours == 0, ours == 1])
        self.assertLess(max(c[1] for c in casts), level.TEST)

    def test_the_table_of_a_match_counts_for_our_team(self):
        from research.brain import level
        teams = [dict(gf=0, shots=3, targets=1, transfers=2, controlTicks=900), dict(gf=1, shots=1, targets=0, transfers=1, controlTicks=300)]
        shift = lambda ours, start: (dict(ours=ours, lineup="2v2", start=start, seconds=30, frames=900, teams=teams[::1 - 2 * ours], dice=[dict(who="link"), dict(who="house")]), None)
        numbers = np.zeros((900, 5)), np.zeros(900)
        with mock.patch.object(level, "load", lambda _: [shift(ours, start) for start in "abc" for ours in (0, 1)]), mock.patch.object(level, "moments", lambda *_: numbers):
            out = level.played("x")
        self.assertIn("6 shifts from 3 openings", out[0])
        self.assertIn("12 dice at loose pucks, a guest at 6", out[0])
        self.assertIn("goals 0:6, shots 18:6, on target 6:0, passes 12:6, seconds with the puck 54:18", out[1])
        self.assertIn("seconds with the puck: +6.000 (+6.000 to +6.000)", out[2])

    def test_an_opening_from_one_side_only_does_not_count_in_the_comparison(self):
        from research.brain import level
        team = lambda ticks: dict(gf=0, shots=0, targets=0, transfers=0, controlTicks=ticks)
        shift = lambda ours, start, more: (dict(ours=ours, lineup="4v1", start=start, seconds=30, frames=900, teams=[team(500 + more), team(500)][::1 - 2 * ours], dice=[]), None)
        shifts = [shift(0, "a", 300), shift(1, "a", -100), shift(0, "b", 900)]
        with mock.patch.object(level, "load", lambda _: shifts), mock.patch.object(level, "moments", lambda *_: (np.zeros((900, 5)), np.zeros(900))):
            out = level.played("x")
            del shifts[1]
            alone = level.played("x")
        self.assertIn("3 shifts from 2 openings", out[0])
        self.assertIn("openings that were played from one side only: 1 of 2.", out[2])
        self.assertIn("seconds with the puck: +1.000 (+1.000 to +1.000)", out[3])
        self.assertIn("from one side only: 2 of 2.", alone[-1])

    def test_the_table_has_the_pickups_for_all_dice(self):
        from research.brain import level
        row = dict(kind="loose", ours=2, theirs=2, reach=3., rival=4., why="his", goal=0, odds=list(level.ODDS), **{k: 1 for k in level.WHAT})
        facts = dict(start="x", frames=900, game=True, his=1, guest=1, ms=None, teams=[dict(gf=0, shots=0, targets=0, transfers=0, controlTicks=0)] * 2)
        table = [dict(row, shift=k, who=who) for k in range(6) for who in ("link", "house")]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(level, "load", lambda _: [(facts, None)]), mock.patch.object(level, "came", lambda *_: table):
            out = [x for x in level.told(Path(d)) if " : house " in x]
            two = [dict(r, odds=[0, .5, 0, 0, 0, .5], who="search" if r["who"] == "house" else "link", kept=1) for r in table]
            with mock.patch.object(level, "came", lambda *_: two):          # the house player never played, so Link is the measure
                other = level.told(Path(d))
        self.assertTrue(out[0].startswith("all ") and all(name in out[0] for name in level.WHAT.values()), out[0])
        self.assertFalse([x for x in out[1:] if "pickup 1 s" in x])
        self.assertTrue([x for x in other if "range of the difference to Link, whole shifts" in x], other)
        self.assertTrue([x for x in other if x.startswith("all ") and " search   6 : link   6 " in x], other)
        self.assertTrue([x for x in other if x.startswith("search hit it himself 6 times. Half a second later it is, of 100, on our blade 100")], other)

    def test_a_folder_keeps_to_what_it_was_begun_with(self):
        from research.brain import level
        from research.brain.exam import write
        cast = dict(match=None, brains=["ab"], odds=list(level.ODDS), stay=None, seconds=30, game=True, rink=False)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual([level.begun(Path(d), cast) for _ in range(2)], [[], []])
            self.assertEqual([level.begun(Path(d), c) for c in (dict(cast, brains=["cd"]), cast)], [[], []])     # nothing was played, so nothing is lost
            write(Path(d) / "proof.json", dict(same=True))
            self.assertEqual(level.begun(Path(d), dict(cast, brains=["cd"], seconds=5)), ["brains", "seconds"])
            self.assertEqual([level.begun(Path(d), dict(cast, first=k)) for k in (0, 9)], [[], ["first"]])      # a file that does not say it began with 0
            (Path(d) / "cast.json").unlink()                                # a folder from before
            (Path(d) / "shifts").mkdir()
            write(Path(d) / "shifts" / "0001.json", dict(format=level.FORMAT))
            self.assertIsNone(level.begun(Path(d), cast))
            self.assertFalse((Path(d) / "cast.json").exists())

    def test_the_small_run_begins_anew_only_where_nothing_is_lost(self):
        from research.brain import level
        from research.brain.exam import write
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "level-1"
            self.assertTrue(level.small(folder))
            (folder / "shifts").mkdir(parents=True)
            self.assertFalse(level.small(folder))                           # nobody knows whose they are
            for k, facts, small in ((1, dict(seconds=3, game=False), True), (2, dict(seconds=3, game=True), False), (2, dict(seconds=30, game=False), False),
                                    (2, {}, False), (2, dict(seconds=3, game=False), True), (3, dict(seconds=3, game=False), True), (4, dict(seconds=3, game=False), False)):
                write(folder / "shifts" / f"{k:04d}.json", facts)
                self.assertEqual(level.small(folder), small, (k, facts))

    def test_no_lesson_begins_where_a_test_or_an_exam_begins(self):
        from research.brain import level, openings
        names = {True: set(), False: set()}
        d = openings.stored("learn")
        for test in names:
            pick = level.deck(test)
            for name in level.CYCLE:
                names[test] |= {pick(name, j).id for j in range(level.TEST if test else 28)}
        self.assertFalse(names[True] & names[False])
        self.assertEqual((len(names[True]), len(names[False])), (108, 252))
        games = {int(x.split("-G")[1].split("-")[0]) for x in names[True] | names[False]}
        self.assertFalse(games & {*range(85, 90), *range(113, 200)})
        self.assertEqual(len(d["line"]), 440)


@unittest.skipUnless(torch and weights(), "The house weights are not installed")
class TheLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_with_the_switch_on_house_player_every_number_is_the_same(self):
        """In our pond, which asks the same hook. The film of the plain house player against a line with both switches on him."""
        from research.brain import level
        with tempfile.TemporaryDirectory() as d:
            r = level.tries(Path(d), level.deck(), False, 1)
        self.assertEqual((r["same"], r["his"], r["decisions"]), (True, 6 * 30, 30))
        self.assertEqual(set(r["guests"]), {"link", "pickup"})

    def test_a_guest_reads_the_numbers_by_name(self):
        """The order in which the frozen code writes them is not the order of the contract."""
        from examples.drive.check import data
        from phl_brains import FIELDS
        from research.brain.level import CONTROLS, Guest
        from research.carrier.pickup import Pickup
        row = np.r_[data()["obs"][0, :152], np.zeros(8)].astype("f")
        x = {k: float(row[FIELDS.index(k)]) for k in sorted(FIELDS)}
        aim = x["base.pitch"], x["base.yaw"], x["base.roll"]
        guest = Guest("pickup")
        guest.sit(x, aim)
        self.assertEqual(guest.step(x), dict(zip(CONTROLS, map(float, Pickup()(row)))))
        link = Guest("link")
        link.sit(x, aim)
        self.assertEqual(set(link.step(x)) - set(CONTROLS), set())

    def test_only_the_seat_of_the_guest_changes(self):
        from research.brain import level
        with tempfile.TemporaryDirectory() as d:
            result, one, tape = level.leg(Path(d) / "x", level.deck()("2v2", 7), 1, level.Dice(level.only("pickup"), 1), None, False)
            s = level.sheet(result, one, tape)
        mine = one.who > 0
        self.assertTrue(mine[:, 0].any())
        self.assertFalse(mine[:, 5:].any())
        other = np.abs(tape["orders"][:len(mine), :, :8] - tape["commands"][..., :8]).max(-1) > 0
        self.assertFalse((other & ~mine).any())
        self.assertTrue(other[mine].any())
        self.assertEqual(one.his + int(mine.sum()), 6 * len(mine))
        first = int(mine[:, 0].argmax())                        # he begins where the stick was told to be, so no jump
        aim = np.abs(tape["commands"][first, 0, 6:8] - tape["extra"][first, 0, :2])
        self.assertTrue((aim <= (14.1, 27.1)).all(), aim)
        self.assertEqual({k: len(v) for k, v in s.items() if k in ("puck", "body", "who", "commands")}, dict(puck=31, body=31, who=30, commands=30))

    def test_the_better_teacher_says_what_link_did_when_he_had_the_seat(self):
        from research.brain import level
        opening = level.deck()("2v2", 7)
        with tempfile.TemporaryDirectory() as d:
            _, one, tape = level.leg(Path(d) / "x", opening, 3, level.Dice(level.only("link")), level.Dice(level.only("link")), False)
        T = len(tape["commands"])
        house, busy = tape["orders"][:T], tape["busy"][:T]
        orders, now, where = level.better(tape, opening, house, busy, 90, (0, 1))
        both = where & (one.who[:T] == level.BOX.index("link"))
        self.assertGreater(both.sum(), 30)
        self.assertGreater(both.sum(), .95 * max(where.sum(), (one.who[:T] > 0).sum()))     # they agree when a puck is loose and whose it is
        off = np.abs(orders[..., :8] - tape["commands"][..., :8])[both]                     # his stick is not quite where he had told it to be
        self.assertGreater((off <= [0, 0, 0, 0, 0, 1, .5, .5]).all(-1).mean(), .9, off.max(0))      # so the roll may be a step off and the angles half a degree
        self.assertLess(off[:, 6:].max(), 6)                                                # and more in a quick turn, where the stick is behind his word
        self.assertTrue((orders[~where] == house[~where]).all() and (now[~where] == busy[~where]).all())
        self.assertGreater((np.abs(orders[..., :8] - house[..., :8]).max(-1) > .01)[where].mean(), .5)      # and it is not what the house player would do

    def test_the_lessons_get_links_word_at_loose_pucks_and_the_house_players_word_everywhere_else(self):
        """One stored shift of the night's loop, played by a brain that knows nothing. The moments must be those of the line that played LEVEL-1."""
        from phl_brains.ctu.protocol import Frame
        from research.brain import apprentice, helper, house, level, net
        from research.brain.player import Player
        import torch
        torch.manual_seed(0)
        brain, start, seen, sure = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16).eval(), level.deck(), 0, []
        for name, seconds in (("3v2", 4), ("2v1", 4)):
            opening, ticks = next(o for o in (start(name, j) for j in range(28)) if o.kind.startswith("loose")), 30 * seconds
            with tempfile.TemporaryDirectory() as d:
                apprentice.pond_leg(Path(d) / "x", opening, seconds, Player(brain, seed=1))
                with np.load(Path(d) / "x" / "tape.npz", allow_pickle=False) as z:
                    tape = {k: z[k] for k in ("f", "b", "spin", "extra", "commands")}
                with np.load(Path(d) / "x" / "house.npz", allow_pickle=False) as z:
                    said, swung = z["orders"], z["busy"]
            orders, busy, links = apprentice.teach(tape, opening, said, swung, ticks)
            better, now, where = level.better(tape, opening, orders, busy, ticks)
            self.assertEqual(links, helper.alone(opening.roles))
            self.assertTrue((better[~where] == orders[~where]).all() and (now[~where] == busy[~where]).all())
            # the line of LEVEL-1 looks at the same film, decision by decision, with Link in the box of every team that is not a lone man
            ear = SimpleNamespace(orders=[], busy=[])
            one = level.Line(opening, ticks, *(None if k in links else level.Dice(level.only("link")) for k in (0, 1)))
            one.ears = [ear]
            begins = 0
            for t in range(len(orders)):
                ear.orders.append(orders[t])
                ear.busy.append(busy[t])
                f = tape["f"][t].copy()
                f[0] = t
                out, _ = one.step(Frame(f, tape["spin"][t], tape["b"][t], tape["extra"][t]), orders[t], {})
                self.assertEqual((one.who[t] > 0).tolist(), where[t].tolist(), f"{name}, decision {t}")
                for seat in np.flatnonzero(where[t] & ~(where[t - 1] if t else np.zeros(10, bool))):
                    begins += 1                 # his first word of a moment. After that his stick is somewhere else here, because he does not hold it
                    self.assertEqual(out[seat].tolist(), better[t, seat].tolist())
            seen += begins
            lesson = house.sheet(tape, opening, better, now, 0, ticks)         # and it goes into a lesson as before
            two = np.stack([where[:, k] for k in house.SEATS], 1)
            self.assertTrue((lesson["controls"][two] == np.stack([better[:, k, :8] for k in house.SEATS], 1)[two]).all())
            sure += lesson["mask"][two].tolist()
        self.assertGreater(seen, 1)             # 4 or 5 here, other machines round other shifts
        self.assertGreater(len(sure), 60)
        self.assertGreater(np.mean(sure), .8)

    def test_our_brain_thinks_along_and_hears_what_its_seats_really_did(self):
        from research.brain import level, net
        brain, heard, hear = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16).eval(), [], level.Ours.hear

        def listen(ours, orders):
            hear(ours, orders)
            heard.append((ours.side, np.array(orders), ours.said.copy(), ours.player.memory[0, :, 16:20].numpy().copy()))

        with tempfile.TemporaryDirectory() as d, mock.patch.object(level.Ours, "hear", listen):
            for name in ("brain", "house"):
                switches = [level.Dice(level.only(name), k, brain=brain) for k in (0, 1)]
                _, one, tape = level.leg(Path(d) / name, level.deck()("2v2", 7), 1, *switches, False)
                if name == "brain":
                    mine = one.who == level.BOX.index("brain")
                    for (side, orders, said, memory), n in zip(heard, np.repeat(np.arange(30), 2)):
                        self.assertTrue((orders == tape["commands"][n, 5 * side:5 * side + 4, :8]).all())
                        for j in range(2):
                            self.assertEqual((memory[j] - 1).tolist(), net.encode(torch.tensor(orders[j]))[:].tolist())
                            if mine[n, 5 * side + j]:
                                self.assertTrue((orders[j] == said[j]).all())
                        self.assertFalse(memory[2:].any())
                    self.assertGreater(mine.sum(), 20)
                    self.assertFalse((np.abs(tape["orders"][:30, :, :8] - tape["commands"][..., :8]).max(-1) > 0)[~mine].any())
                else:                           # he thinks along and gets no seat: the film of the plain house player
                    self.assertFalse(one.who.any())
                    self.assertTrue((tape["orders"][:30, :, :8] == tape["commands"][..., :8]).all())

    def test_the_slow_rink_plays_several_shifts_side_by_side_and_equal_brains_think_together(self):
        from research.brain import level, net
        brain, start = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16).eval(), level.deck()
        teams, together = [], level.Ours.together

        def count(some, n, ticks):
            teams.append(len(some))
            if n == 0:                          # one team alone says the same as in the game
                for ours, frame, late in some:
                    alone = level.Ours(brain, ours.side, ours.roles, 5)
                    alone.think(frame, late, 0, ticks)
                    again = level.Ours(brain, ours.side, ours.roles, 5)
                    together([(again, frame, late)], 0, ticks)
                    self.assertTrue((alone.said == again.said).all() and torch.equal(alone.player.memory, again.player.memory))
            together(some, n, ticks)

        jobs = [(start("2v2", 7), [level.Dice(level.only("brain"), 1, brain=brain), level.Dice(level.only("house"), 2, brain=brain)]),
                (start("2v1", 3), [level.Dice(level.only("link"), 3), None])]
        with mock.patch.object(level.Ours, "together", staticmethod(count)):
            out = level.rinks(jobs, 1, 3)
        self.assertEqual(teams, [2] * 30)
        for (result, one, tape), (opening, _) in zip(out, jobs):
            self.assertEqual((result["frames"], result["start"], tape["ticks"].shape), (30, opening.id, (100, 623)))
            s = level.sheet(result, one, tape)
            self.assertEqual(s["hit"].shape, (30, 10))
            self.assertFalse(s["other"][s["who"] == 0].any())       # the house player's seats get his orders
        self.assertTrue((out[0][1].who[:, :5] > 0).any())
        self.assertFalse(out[0][1].who[:, 5:].any())

    def test_the_whole_command_stops_at_other_values_and_the_small_run_deletes_no_real_shift(self):
        """In our pond, where a shift of the small run is three seconds long."""
        from contextlib import redirect_stdout
        from io import StringIO
        from research.brain import level
        from research.brain.exam import read
        small = level.tries
        with tempfile.TemporaryDirectory() as d, mock.patch.object(level, "ROOT", Path(d).resolve()), mock.patch.object(level, "tries", lambda *a: small(*a[:3], 1, *a[4:])), \
                redirect_stdout(StringIO()) as said:
            folder, count = Path(d) / "level-1", lambda: {p.name: p.read_bytes() for p in (Path(d) / "level-1").rglob("*") if p.suffix in (".json", ".npz", ".zip")}
            line = ["level-1", "--no-game", "--seconds", "1", "--shifts"]
            self.assertEqual(level.main([*line, "1"]), 0, said.getvalue())
            before = count()
            self.assertEqual(sorted(before), ["0001.json", "0001.npz", "cast.json", "level-1.zip", "proof.json"])
            self.assertEqual(level.main([*line, "2", "--odds", *"10000"]), 1)
            self.assertEqual(level.main([*line, "2", "--rink"]), 1)
            self.assertEqual(said.getvalue().count("SUMMARY This folder was begun with other values for "), 2)
            self.assertIn("other values for odds.", said.getvalue())
            self.assertEqual(level.main(["level-1", "--smoke", "--shifts", "1"]), 0, said.getvalue())
            self.assertEqual(level.main(["level-1", "--smoke", "--table"]), 0)
            self.assertEqual(count(), before)
            self.assertTrue((Path(d) / "local" / "level-smoke" / "shifts" / "0001.npz").exists())
            self.assertEqual(level.main(["--smoke", "--shifts", "1", "--odds", *"10000"]), 0, said.getvalue())      # a small run always begins anew
            later = ["level-4", *line[1:], "1", "--first", "10", "--odds", *"01000", "--stay", *"11000"]       # a second run with other openings and dice
            self.assertEqual(level.main(later), 0, said.getvalue())
            self.assertEqual(level.main([*later[:6], *later[8:]]), 1)           # the same without --first
            self.assertIn("other values for first.", said.getvalue())
            told = read(Path(d) / "level-4" / "shifts" / "0001.json")
            self.assertEqual((told["lineup"], told["start"]), (level.plan(10)[0], level.deck()(*level.plan(10)).id))
            self.assertTrue({x["who"] for x in told["dice"] if x["kind"] == "loose"} <= {"link"})
            (folder / "cast.json").unlink()
            self.assertEqual(level.main([*line, "2"]), 0, said.getvalue())      # a folder from before goes on
            self.assertEqual(said.getvalue().count("This folder was begun before"), 1)
            self.assertTrue((folder / "shifts" / "0002.npz").exists())

    def test_the_whole_command_with_a_rink_of_paper(self):
        """As CODEX types it, with research.teamplay.play and the real house player. Only the game itself is missing."""
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        import zipfile
        from phl_brains.ctu import install, runner, series
        from research.brain import level, net
        from tests.test_pass_across import Paper

        class Rink(Paper):
            pack = runner.Ice.pack

            def __init__(self, runtime, version, out):
                super().__init__()
                self.out = Path(out)

            def __enter__(self):
                self.out.mkdir(parents=True, exist_ok=False)        # as the real one: the folder must be new
                return self

            def __exit__(self, *error):
                self.proof = dict(ticks=self.total - 55)

        small = level.tries
        with tempfile.TemporaryDirectory() as d, mock.patch.object(runner, "Ice", Rink), mock.patch.object(series, "cached_version", lambda build: SimpleNamespace(ctu="x")), \
                mock.patch.object(install, "installed", lambda version: ("nowhere", None)), mock.patch.object(level, "tries", lambda *a: small(*a[:3], 1, *a[4:])), \
                redirect_stdout(StringIO()) as said:
            line = [str(Path(d) / "level-1"), "--seconds", "1", "--shifts"]
            self.assertEqual(level.main([*line, "1"]), 0, said.getvalue())
            self.assertEqual(level.main([*line, "2"]), 0, said.getvalue())      # the same line goes on
            text = said.getvalue()
            with zipfile.ZipFile(Path(d) / "level-1" / "level-1.zip") as z:
                files, facts = z.namelist(), json.loads(z.read("shifts/0001.json"))
            left = sorted(p.name for p in (Path(d) / "level-1").iterdir())
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(d) / "brain.npz")
            games = [str(Path(d) / "match"), "--seconds", "1", "--shifts", "2", "--match", "brain", "--brain", str(Path(d) / "brain.npz") + "@teacher", "--stay", *"01000"]
            self.assertEqual(level.main(games), 0, said.getvalue())
            last = said.getvalue()[len(text):]
            with_search = [str(Path(d) / "level-5"), "--seconds", "1", "--shifts", "1", "--odds", *"010001"]
            if ice():
                self.assertEqual(level.main(with_search), 0, said.getvalue())
                self.assertRegex(said.getvalue()[len(text) + len(last):], "Guests had {'link': [0-9]+, 'pickup': [0-9]+, 'search': [0-9]+} decisions")
        self.assertIn("the switch against the house player: 2 shifts from 1 openings where no die of ours has fallen", last)
        self.assertRegex(last, "who sat down: brain [0-9a-f]{16}@teacher")
        self.assertRegex(last, "Guests had {'link': [0-9]+, 'pickup': [0-9]+, 'brain': [0-9]+} decisions")
        self.assertEqual(text.count("SUMMARY READY. The game and all players work. 30 decisions"), 1, text)
        self.assertIn("every number is the same", text)
        self.assertEqual(files, ["SUMMARY.md", "proof.json", "shifts/0001.json", "shifts/0002.json", "log.txt", "shifts/0001.npz", "shifts/0002.npz"])
        self.assertTrue(facts["game"])
        self.assertEqual(facts["frames"], 30)
        self.assertNotIn("tries", left)
        self.assertFalse([x for x in left if x.startswith("room")])


if __name__ == "__main__":
    unittest.main()
