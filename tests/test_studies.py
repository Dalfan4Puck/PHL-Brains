"""The tables of the newest studies come from their results, and their brains from their scripts."""
from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, main, skipUnless
import json
import re

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"


def load(study, file="results"):
    return json.loads((RESEARCH / study / f"{file}.json").read_text(encoding="utf-8"))


def whole(v):
    """A change in whole numbers, with a real minus sign and a plain zero."""
    return f"{round(v):+}".replace("-", "−") if round(v) else "0"


def points(cell, digits=1):
    """A share and its interval, in points and with real minus signs."""
    return "{:+.{d}f} [{:+.{d}f}, {:+.{d}f}]".format(*(100 * v for v in cell), d=digits).replace("-", "−")


class StudiesTest(TestCase):
    def has(self, study, *parts):
        text = " ".join((RESEARCH / study / "README.md").read_text(encoding="utf-8").replace("**", "").split())
        for part in parts:
            with self.subTest(study=study, text=part):
                self.assertIn(part, text)

    def test_when_to_shoot(self):
        people, bots = load("when_to_shoot")["people"], load("when_to_shoot")["bots"]
        for v in people["distance"][:6]:
            self.has("when_to_shoot", "| {:,} | {:,} | {:.1%} | {:.1%} |".format(
                v["keeps"], v["shots"], v["keep"][0], v["shoot"][0]))
        for v in people["distance"][:4]:
            low, high = v["metres"]
            every = v["every_moment"]["shoot_minus_keep"]
            self.assertLess(every[0], v["shoot_minus_keep"][0])
            self.has("when_to_shoot", f"| {low} to {high} m | {100 * v['shoot_minus_keep'][0]:+.1f} [",
                     f"| {100 * every[0]:+.1f} [")
        far = people["every_moment"]["20 to 32 m"]["shoot_minus_keep"]
        self.assertLess(far[2], 0)
        self.has("when_to_shoot", "| 20 to 32 m | {} | {} |".format(points(people["from_20_to_32_m"]["shoot_minus_keep"]), points(far)),
                 "is gone ({})".format(points(people["no_shot_for_3_s"]["20 to 32 m"]["shoot_minus_keep"])),
                 f"That leaves {bots['shots']} shots.", f"of {bots['shots']} are from beyond 20 metres")
        for v in bots["distance"]:
            self.has("when_to_shoot", "| {shots} | {on_target} | {straight_in} | {team_scored_in_time} |".format(**v))

    def test_line_pickup(self):
        study = load("line_pickup")
        for name, v in study["formats"].items():
            self.has("line_pickup", "| {:.1f} s{} | {:.1f} s{} |".format(
                v["untouched"], " in every 30" * (name == "1v1-g"), v["later_than_a_person"], " in every 30" * (name == "1v1-g")))
        v = study["formats"]["2v2-g"]
        self.has("line_pickup", f"in {v['over_a_second_late']} of {v['chances']} chances. In {v['body_within_2_m']} of those",
                 f"In {v['body_2_to_3_5_m']} more he")
        for m in study["matches"]:
            self.has("line_pickup", "| {approaches} | {first} | {mate} | {rival} | {nobody} | {wait:.2f} s |".format(**m))

    def test_shot_choice(self):
        study = load("shot_choice")
        for part in ("fit", "check"):
            r = study[part]
            before, after = r["policies"]["Original"], r["policies"]["Simulated swing"]
            gain = "{:+.0f} [{:+.0f}, {:+.0f}]".format(*after["against_original"]["on"])
            self.has("shot_choice", f"{after['counts']['on']}, {gain} | {after['gained']} / {after['lost']} |",
                     f"{after['counts']['on']} of {r['starts']:,}", f"instead of {before['counts']['on']}")
        games = [v["after"] - v["before"] for v in study["check"]["by_game"].values()]
        self.assertEqual((sum(g > 0 for g in games), sum(g < 0 for g in games), len(games)), (5, 1, 9))

    def test_shot_choice_goals(self):
        """The table of real goals, what the page says about it, and the other pages that quote it."""
        found, study = load("shot_choice", "goals"), load("shot_choice")
        rows = found["choosers"]
        first, mine, brain = (rows[k] for k in ("Original", "Simulated swing", "The same, squeezed into a brain file"))
        change = lambda r: "{}, {} [{}, {}]".format(r["count"], *map(whole, r["against_original"]))
        for words, name in {"Simulated swing": "Simulated swing",
                            "Simulated swing, even for a small promise": "Simulated swing, any promise",
                            "Only 5 degrees more or less swing": "Simulated swing, 5 degrees more or less only",
                            "The copy in a brain file": "The same, squeezed into a brain file",
                            "Simulation, corrected on other games": "Simulation corrected on other games",
                            "Learned formula of the example": "Ridge of the example, other games",
                            "The same formula, retuned": "The same formula, retuned",
                            "Always 5 degrees less": "Always 5 degrees less",
                            "Always 5 degrees more": "Always 5 degrees more",
                            "Always the main aim, with a jump": "Hold the main aim"}.items():
            r = rows[name]
            self.has("shot_choice", "| {} | {} | {} | {gained} / {lost} | {} / {} / {} | {} |".format(
                words, r["changed"], change(r["goals"]), *r["goals"]["games"], change(r["hard"]), **r["goals"]))
        for name, r in study["check"]["policies"].items():      # the same picks as in run.py
            early = rows[name]["early"]
            self.assertEqual((early["count"], early["gained"], early["lost"]), (r["counts"]["on"], r["gained"], r["lost"]), name)

        starts, goals, hard = found["starts"], first["goals"]["count"], first["hard"]["count"]
        some, every, most = found["some_swing_scores"], found["every_swing_scores"], found["by_promise"]["over 0.4"]
        few = rows["Simulated swing, 5 degrees more or less only"]["placed"]
        versions = {k: r["goals"]["count"] for k, r in found["other_versions"].items() if k != "as chosen"}
        control = versions.pop("control: choices the wrong way round")
        self.assertEqual((len(versions), rows["Always 5 degrees more"]["hard"]["games"]), (11, [0, 0, 9]))
        self.assertEqual((brain["goals"]["gained"], brain["goals"]["lost"], found["without_an_end"]), (1, 1, 0))
        self.has("shot_choice", f"| Original | 0 | {goals} | | | {hard} |", f"already scores {goals} times",
                 "scores from {} of {} moments and the original from {} ({}, interval {} to {})".format(
                     mine["goals"]["count"], starts, goals, *map(whole, mine["goals"]["against_original"])),
                 "wins {gained} goals and loses {lost}. Hard goals".format(**mine["goals"]),
                 f"hardly change, {mine['hard']['count']} instead of {hard}",
                 "the original scores {:.0f} of {} and the new swing {:.0f}".format(
                     most["before"] * most["starts"], most["starts"], most["after"] * most["starts"]),
                 f"score {min(versions.values())} to {max(versions.values())}, and a control", f"wrong way round scores {control}",
                 *(f"gives {rows[k]['hard']['count']} hard goals instead of {hard}" for k in ("Always 5 degrees more", "Hold the main aim")),
                 f"In {some} moments at least one", f"could win only {some - goals} more",
                 f"In {every} moments all 16 go in, and in {starts - some} none. A change drawn at random scores {found['any_change']:.0f}",
                 f"{few['count']} goals land in the outer or upper third of the net instead of {first['placed']['count']}",
                 "({} [{}, {}])".format(*map(whole, few["against_original"])),
                 f"it changes {brain['changed']} of the {starts} swings, wins one goal and loses one",
                 "gives about {} to {}".format(*map(whole, mine["goals"]["wide_interval"])))
        hold, more, less, ridge = (rows[k]["goals"]["count"] for k in (
            "Hold the main aim", "Always 5 degrees more", "Always 5 degrees less", "Ridge of the example, other games"))
        for page, words in (
                ("research/README.md", f"scores from {mine['goals']['count']} of {starts} check moments and the original swing from {goals}"),
                ("CHALLENGE.md", f"which scores {goals}. [Simulating the swing](research/shot_choice/README.md) gets {mine['goals']['count']}"),
                ("examples/STRIKES.md", f"scores from {goals} of these {starts} starts"),
                ("examples/STRIKES.md", f"hold {hold}, +5° {more}, −5° {less}, ridge {ridge}")):
            self.assertIn(words, (ROOT / page).read_text(encoding="utf-8"), page)

    def test_shot_choice_early_look(self):
        """Why the early look was wrong, and what we tried once the goals were known."""
        found = load("shot_choice", "goals")
        first, best, agree = found["choosers"]["Original"], found["best_of_16_by_the_early_look"], found["rank_agreement"]
        early, seemed = found["choosers"]["Simulated swing"]["early"], found["shots_it_seemed_to"]["gain"]
        for r in found["touch"]:
            a, b = r["ticks"]
            when = f"{a / 100:.2f} s or more" if b == 99 else f"{a / 100:.2f} to {(b - 1) / 100:.2f} s".replace("0.00 ", "0 ")
            places = (f"{round(r[k], 1) + 0.0:.1f}".replace("-", "−") for k in ("early_place", "place"))
            self.has("shot_choice", "| {} | {:,} | {:.0%} | {:.0%} | {} m | {} m |".format(when, r["swings"], r["early"], r["goals"], *places))
        after = {k: r["goals"]["count"] for k, r in found["tried_after_the_look"].items()}
        self.assertEqual((len(after), max(after.values())), (6, first["goals"]["count"]))       # six tries, and none is better
        self.has("shot_choice", f"The gain of {early['gained'] - early['lost']} shots",
                 "calls {early:,} of the {swings:,} swings on target, and {goals:,} go in. Only {both:,} are the same".format(**found),
                 f"agree on {found['agree']:.0%} of the swings",
                 "won {starts} shots. The original swing had scored on {original} of them".format(**seemed),
                 f"the early look ({agree['early']:.2f}, where 1 is perfect) and not at all with the goals ({agree['goals']:.2f})",
                 f"gets {best['goals']['count']} goals. More of them are well placed, {best['placed']['count']} instead of {first['placed']['count']}",
                 f"after its last push: {after['reads the puck after the last push']} goals",
                 "check games: {}, {} and {}".format(*sorted(n for k, n in after.items() if "taught" in k)),
                 f"no player can know: {after['knows the rest of the swing']}.",
                 f"after the last push: {after['knows the rest of the swing, reads after the last push']}.",
                 f"All {found['swings']:,} have a clear end", f"the same in all but {found['early_look_differs_in_the_replay']}")

    @skipUnless(find_spec("numpy"), "NumPy required")
    def test_goals_are_compared_game_by_game(self):
        import numpy as np
        from research.shot_choice.goals import compare
        new, old, game = (np.array(v) for v in ([1, 1, 1, 0, 1, 1], [0, 1, 1, 0, 1, 1], [7, 7, 8, 8, 9, 9]))
        r = compare(new > 0, old > 0, game)
        self.assertEqual([r[k] for k in ("count", "gained", "lost", "games")], [5, 1, 0, [1, 2, 0]])

    @skipUnless(find_spec("numpy"), "NumPy required")
    def test_closed_games_warn(self):
        import warnings
        from unittest import mock
        from research import replays
        with mock.patch.object(replays, "ARRAYS", Path("nowhere")), mock.patch.object(replays, "read", side_effect=LookupError):
            for name in ("G113", "G120"):
                with self.assertWarnsRegex(UserWarning, name + " is closed"), self.assertRaises(LookupError):
                    replays.load(name)
            with warnings.catch_warnings(), self.assertRaises(LookupError):
                warnings.simplefilter("error")
                replays.load("G112")

    @skipUnless(find_spec("numpy"), "NumPy required")
    def test_the_check_games_never_teach(self):
        from research.approach.export import CHECK, FIT, group
        self.assertEqual([group(g) for g in (84, 85, 89, 90, 104)], [FIT, CHECK, CHECK, FIT, FIT])
        self.assertNotIn(group(113), (FIT, CHECK))

    def test_approach(self):
        study = load("approach")
        table = {k: study["the second before the line"][k]["points"]["all"] for k in ("any hard shot", "on target", "lost to a rival")}
        for name, habit in (("Speed toward the net at the line", "net_speed"), ("Body turns to the net", "body"),
                            ("Path turns to the net", "path"), ("Forward key", "forward"), ("Speeds up", "speeds_up"),
                            ("Pivot key", "pivot"), ("Strafe key", "strafe"), ("Turning, either way", "turning")):
            cells = ("{:+.1f} [{:.1f}, {:.1f}]".format(*(v + 0.0 for v in t[habit])).replace("+0.0 ", "0.0 ").replace("-", "−")
                     for t in table.values())
            self.has("approach", f"| {name} | {' | '.join(cells)} |")
        people, bots = study["chances"]["people"], study["chances"]["bots"]
        for name, cell in (("A chance for the shooter", lambda r: r["shooter, any pressure"]["1+"]),
                           ("A chance with 5 degrees of net or more", lambda r: r["net in view"]["share"]),
                           ("A chance with a rival blade within 3 m", lambda r: r["shooter, under pressure"]["1+"]),
                           ("Our main measure", lambda r: r["main measure"])):
            self.has("approach", f"| {name} | " + " | ".join(
                "{:.0f}% [{:.0f}, {:.0f}]".format(*(100 * v for v in cell(r))) for r in (people, bots)) + " |")
        self.has("approach", *("{:.0f}% [{:.0f}, {:.0f}]".format(*(100 * v for v in r[k])) for r, k in (
            (bots, "sees the net"), (bots, "chance once he sees it"))),
            "in {:.0f}% of their entries [{:.0f}, {:.0f}]".format(*(100 * v for v in people["sees the net"])))
        tapes = study["film on recordings"]
        rows = [[r[k] for k in ("chances", "net_in_view", "would_shoot")] for r in tapes.values()]
        self.has("approach", "| All eleven series | {:.1f} | {} | {} | {} |".format(
            sum(r["minutes"] for r in tapes.values()), *map(sum, zip(*rows))))
        pulse = study["pulse on recordings"].values()
        self.has("approach", "It finds {} chances on these recordings, {} of them with net in view, and would shoot {} times".format(
            *(sum(r[k] for r in pulse) for k in ("chances", "net_in_view", "would_shoot"))))

    def test_sides(self):
        study = json.loads((RESEARCH / "approach/sides.json").read_text(encoding="utf-8"))
        signed = lambda v: f"{v:.2f}".replace("-", "−")
        for series, label in (("1v1 against Gather", "1v1 against Gather"), ("2v2 against Rush", "2v2 against Rush"),
                              ("5v5 against Rush", "5v5 against Rush")):
            for side, words in (("stick side", "net on the stick side"), ("other side", "other side")):
                r = study["Cradle, more than 22 m out"][series][side]
                self.has("approach", "| {}, {} | {} | {} | {} | {}% |".format(label, words, *(signed(r[k]) for k in (
                    "wish to turn to the net", "wish to curl after the puck", "he turns")), r["puck on the backhand, %"]))
        turns = study["how people turn to the net"]
        both = [turns["stick side"], turns["other side"]]
        people = study["entries of people"]
        self.has("approach", "We followed {:,} carries".format(sum(r["carries"] for r in both)),
                 "we took {:,} single hard turns".format(sum(r["single hard turns"] for r in both)),
                 "{}% of their entries end with a hard shot on target".format(people["on target"]["stick side"]),
                 "Hardest 0.2 seconds, middle carry | {} | {} |".format(*(r["hardest 0.2 s, quarters"][1] for r in both)),
                 "faster than 0.75 | {}% | {}% |".format(*(r["turning done faster than 0.75 rad/s, %"] for r in both)))
        kept = "by {}: from, turns, still has it 0.2 s later %"
        for label, table, row in (("Had it for less than 0.2 seconds before the turn", "seconds with the puck before", 0),
                                  ("For 0.2 to 0.4 seconds", "seconds with the puck before", 1),
                                  ("For longer", "seconds with the puck before", 2),
                                  ("Turned for 0.2 to 0.7 seconds", "length", 1), ("Turned for longer", "length", 2)):
            self.has("approach", f"| {label} | " + " | ".join(f"{r[kept.format(table)][row][2]}%" for r in both) + " |")

    def test_what_failed_before(self):
        """The row of the feet that aimed earlier and lost more pucks, and what would give a bot more chances."""
        rink = json.loads((RESEARCH / "approach/practice.json").read_text(encoding="utf-8"))
        def cells(name, what):
            files = rink[name]["files"]
            return files["none"][what]["value"], *(files[x][what] for x in ("free+net+early", "free+net+sprint"))
        before, *after = cells("1v1-g", "lost to a rival")
        self.has("approach", "a rival took the puck in {:.0%} and {:.0%} of the entries, not {:.0%}: ".format(*(x["value"] for x in after), before)
                 + " and ".join("+{:.1f}{} [{:.1f}, {:.1f}]".format(100 * x["change"][0], word, *(100 * v for v in x["change"][1:]))
                                for x, word in zip(after, (" points", ""))))
        before, *after = cells("2v2-g", "main measure")
        self.has("approach", "In 2v2 our main measure fell from {:.0%} to {:.0%} and {:.0%}".format(before, *(x["value"] for x in after)))
        bots = load("approach")["chances"]["bots"]
        n, r = bots["a rival came"], bots["chance if a rival came"]
        now, place, feet, both = (round(n * r[k]) for k in ("now", "place always right", "feet always right", "hands, distance and angle always right"))
        self.has("approach", f"{n} entries of bots had a rival near, and {now} of them a chance.", f"always right it would be {place}, with the right angle as well {feet}.",
                 f"and the angle were always right it would be {both}.")

    def test_drill_trips_and_aim(self):
        """The three tables about what new feet did, how far he gets, and how people face when they shoot."""
        def read(name):
            return json.loads((RESEARCH / f"approach/{name}.json").read_text(encoding="utf-8"))
        rink = read("drill")["packs 9-12"]["net on the stick side"]
        self.has("approach", f"The rink: {rink['starts']} starts from packs 9 to 12")
        for row, words in (("none, old", "Cradle, old"), ("inside, old", "`inside`, old"), ("none, touch", "Cradle, Touch"),
                           ("inside, touch", "`inside`, Touch")):
            off, control, both = (rink[row][k][0] for k in ("net off the nose", "control", "control with the net in front"))
            line = next(x for x in (RESEARCH / "approach/README.md").read_text(encoding="utf-8").replace("**", "").split("\n")
                        if x.startswith(f"| {words} |"))
            self.assertTrue(line.endswith(f"| {off:.0f}° | {100 * control:.0f}% | {100 * both:.0f}% |"), line)
        trips = read("trips")
        for name, words in (("none-touch", "Cradle"), ("short-touch", "`short`"), ("inside-touch", "`inside`")):
            r, zone = trips[name], trips[name]["zones"]["22.0 to 45 m"]
            self.has("approach", "| {} | {:.0f} s | {} | {} | {} m/s | {}° |".format(
                words, r["seconds with the puck"], r["carries that start outside"], r["of them come inside"],
                zone["m/s closer to the net"], zone["degrees off the nose"]))
        people = trips["people"]
        self.has("approach", "| {:,} | {:.0%} | {} m/s | {}° |".format(
            people["carries that start outside"], people["of them come inside"] / people["carries that start outside"],
            people["zones"]["22.0 to 45 m"]["m/s closer to the net"], people["zones"]["22.0 to 45 m"]["degrees off the nose"]))
        first, second = (read("aim")[k] for k in ("packs 1-8", "packs 9-12"))
        self.has("approach", f"We took {first['shots'] + second['shots']:,} hard shots",
                 "| {:.0%}, {:.0%} |".format(*(r["away_from_the_stick"][0] for r in (first, second))),
                 "| {:.0%}, {:.0%} |".format(*(r["straight_ahead"][0] for r in (first, second))),
                 "| {:.0%}, {:.0%} |".format(*(r["stick_side"][0] for r in (first, second))),
                 "The middle shot has the net {:.0f} and {:.0f} degrees off".format(
                     *(r["size_of_the_angle"][1] for r in (first, second))))
        for r in (first, second):
            self.assertAlmostEqual(sum(x["share"] for x in r["by_angle"]), 1, delta=.005)

    def test_set_up_in_range(self):
        r = json.loads((RESEARCH / "approach/ready.json").read_text(encoding="utf-8"))
        kinds, everybody, bots = ("set up", "in front", "wrong side"), r["people"], [r[k] for k in r if k.endswith("touch")]
        first = everybody["at first"]
        self.assertEqual(sum(first.values()), everybody["visits"])
        self.has("approach", "| People, 120 games of 5v5 | {:,} | {} | {:.0%} |".format(
            everybody["visits"], " | ".join(f"{first[k] / everybody['visits']:.0%}" for k in kinds),
            everybody["wrong side, set up later"] / first["wrong side"]))
        n, wrong = sum(b["visits"] for b in bots), sum(b["at first"]["wrong side"] for b in bots)
        self.has("approach", "| 24 recorded 1v1 shifts with Touch | {} | {} | {} of {} |".format(
            n, " | ".join(f"{sum(b['at first'][k] for b in bots) / n:.0%}" for k in kinds),
            sum(b["wrong side, set up later"] for b in bots), wrong))
        by, late = everybody["by moving"], everybody["half a second after the wrong side"]
        self.has("approach", f"the middle one takes {everybody['seconds until then']} seconds", "{puck} moved the puck across, {nose} turned".format(**by),
                 "side" f"s {everybody['the puck changes sides, per second']} times per second",
                 *("{:.0f}% [{:.0f}, {:.0f}]".format(*(100 * v for v in late[k]["hard_shot"]))
                   for k in ("moved the puck", "turned", "not set up")),
                 "{:.0f} points [{:.0f}, {:.0f}]".format(*(100 * v for v in late["on equal terms"]["puck minus turn"])
                                                         ).replace("-", "−"))

    @skipUnless(find_spec("numpy"), "NumPy required")
    def test_visits(self):
        import numpy as np
        from research.approach.ready import FRONT, READY, WAYS, WRONG, crossings, fixed_by, pose, visits
        net, puck = np.array([40, -40, 5, 5, 40, 40.]), np.array([-1, -1, 1, .1, 1, .2])
        self.assertEqual(pose(net, puck).tolist(), [READY, WRONG, READY, FRONT, WRONG, FRONT])
        n = 60
        far, side, has = np.linspace(25, 19, n), np.where(np.arange(n) < 45, 1., -1.), np.arange(n) < 50
        start = int(np.argmax(far < 22))
        self.assertEqual(list(visits(far, has)), [(False, slice(start, 50))])
        self.assertEqual(list(visits(far, has, [40])), [(True, slice(start, 40))])
        self.assertEqual(crossings(side[start:50], has[start:50]), 1)
        # the net stays on the stick side while the puck goes across, or the puck stays and he turns past the net
        self.assertEqual([WAYS[k] for k in fixed_by(np.array([40, 40, 40.]), np.array([1, .1, -1]))],
                         ["not set up", "not set up", "puck"])
        self.assertEqual([WAYS[k] for k in fixed_by(np.array([40, 15, 5, -20.]), np.ones(4))],
                         ["not set up", "not set up", "nose", "nose"])

    @skipUnless(find_spec("numpy"), "NumPy required")
    def test_export_reads_what_a_brain_reads(self):
        """Our sensors for a replay are the ones the game hands to a brain."""
        import numpy as np
        from phl_brains import FIELDS
        from phl_brains.ctu.geometry import blade, rot
        from phl_brains.ctu.skater import view
        from research.approach.export import features, sensors
        rng, roles = np.random.default_rng(4), np.array([1, 1, 2, 2, 3] * 2, "i1")
        for me, hand in ((0, 1), (0, -1), (5, 1), (5, -1)):
            b = np.zeros((10, 35), "f4")
            b[:, 0], b[:, 1], b[:, 2] = [1] * 5 + [-1] * 5, hand, 1
            b[me, 2], b[me, 4:7], b[me, 11:14] = 0, [-6, 0, 9], [2, 0, 5]
            for part in (slice(7, 11), slice(25, 29)):
                q = rng.normal(size=4) * ([0, 1, 0, 1] if part.start == 7 else 1)
                b[me, part] = q / np.linalg.norm(q)
            b[me, 17], b[me, 19:22], b[me, 22:25], b[me, 29:35] = .6, [1, 0, 1], [-5.5, 1, 10], rng.normal(size=6)
            tip, moves = (v[0] for v in blade(b[me:me + 1]))
            puck = np.r_[tip + [.2, 0, .3], 1., .1, 4.].astype("f4")
            puck[1] = .1
            told = view(b, b, puck, roles, me, np.zeros(8), 0, 90)
            nose = rot(b[me:me + 1, 7:11], [0., 0., 1.])[0]
            body, flag = np.zeros((2, 10, 13)), np.zeros((2, 10, 7), int)
            body[:, me] = [*b[me, [4, 6, 11, 13]], *nose[[0, 2]], .6, *tip, *moves]
            flag[:, me, [0, 2]], flag[1, me, 4:6] = 1, (-1, 1)
            z = sensors(np.tile(puck, (2, 1)), body, flag, me, hand)
            for i, name in enumerate(FIELDS[:41]):
                if name not in ("time", "remaining", "x", "z") and not name.startswith("own_goal"):
                    self.assertAlmostEqual(z[0, i], told[name], places=4, msg=name)
            x = features(z, flag, me)
            self.assertEqual(x.shape, (2, 67))
            self.assertEqual(x[0, 9:14].tolist(), [-hand, 1, 1, 0, 1])

    @skipUnless(find_spec("numpy"), "NumPy required")
    def test_one_moment_before_a_shot(self):
        import numpy as np
        from research.approach.aim import look
        from research.approach.run import NET
        for hand in (1, -1):                        # he skates at the net from 10 m, turned 30 degrees to his stick side
            body, turn = np.zeros((10, 10)), np.radians(30) * hand
            body[0, 1], body[0, 2:4], body[0, 4:6] = NET - 10, [0, 6], [np.sin(turn), np.cos(turn)]
            right = np.array([np.cos(turn), -np.sin(turn)])
            place = body[0, :2] + 1.5 * body[0, 4:6] + .9 * hand * right
            off, way, side, ahead, angle, far = look(np.array([place[0], 0, place[1]]), body, 0, hand)
            np.testing.assert_allclose((off, way, side, ahead, far), (-30, 0, .9, 1.5, 10), atol=1e-6)
            self.assertTrue(56 < angle < 115)       # the shooter may start from here

    def test_feet_before_the_line(self):
        from phl_brains import compile_brain
        from phl_brains.sensors import FIELDS
        from research.approach import make_feet
        # 27 m out with the puck in front of him, the net 19 degrees to his stick side
        seen = {**dict.fromkeys(FIELDS, 0.), "close_control": 1., "hand": 1., "stamina": 1., "wall.distance": 9.,
                "attack_ahead": 1., "goal.right": 9., "goal.ahead": 26., "goal.distance": 27.5, "puck.ahead": 1.7}
        for players, feet in (("teams", 10), ("alone", 8)):                         # the number of the rule for his feet
            for file in make_feet.FILES:
                with self.subTest(players=players, file=file):
                    brain = compile_brain(json.dumps(make_feet.named(file, players)))       # fails beyond any limit
                    on, off = (brain.step(seen, (0., 0., 0., 1., 0., 1., 0., switch)) for switch in (0., 1.))
                    self.assertIn(feet, on.fired)
                    # Cradle's feet follow the puck and turn away from the net. With "free" and "net" they turn to it
                    self.assertEqual(on.controls["strafe"], 1 if "net" in file else -1)
                    self.assertEqual((on.controls["drive"], on.controls["sprint"]), (1, int("sprint" in file)))
                    self.assertNotIn(feet, off.fired)
                    self.assertEqual((off.controls["strafe"], off.controls["drive"]), (0, 0))

    def test_short_turns(self):
        """The puck settles for 9 decisions, he turns for 12 at most, then he is Cradle again."""
        from math import cos, sin
        from phl_brains import compile_brain
        from phl_brains.sensors import FIELDS
        from research.approach import make_feet
        far = "puck_gap", "distance", "threat", "mate_gap"
        seen = {**dict.fromkeys(FIELDS, 0.), **{k: 20. for k in FIELDS if k.endswith(far)}, "close_control": 1.,
                "hand": 1., "stamina": 1., "goal.distance": 30., "puck.ahead": 1.7, "puck.distance": 1.7, "own_goal.ahead": -50.}
        for players in make_feet.FORMATS:
            short, plain = (compile_brain(json.dumps(make_feet.named(f, players))) for f in ("short", "none"))
            memory, off, clocks, same = (0.,) * 8, 1., [], []
            for _ in range(60):
                seen.update({"goal.right": 30 * sin(off), "goal.ahead": 30 * cos(off), "attack_right": sin(off), "attack_ahead": cos(off)})
                now, before = short.step(seen, memory), plain.step(seen, memory)
                clocks.append(memory[1])
                same.append(now.controls == before.controls)
                if memory[1] < 0:
                    self.assertEqual(now.controls["strafe"], 1)
                off, memory = off - .05 * now.controls["strafe"], now.memory
            self.assertEqual(clocks[:12], [*range(10), -12, -11])
            self.assertTrue(all(s for s, clock in zip(same, clocks) if clock >= 0))
            self.assertLess(abs(off), .44)
            away = short.step({**seen, "close_control": 0.}, (0., -5., *memory[2:]))
            self.assertEqual(away.memory[1], 0)

    def test_feet_that_turn_inside(self):
        """With the net on his stick side he turns at a steady pace. On the other side and near the net he is Cradle."""
        from math import cos, sin
        from phl_brains import compile_brain
        from phl_brains.sensors import FIELDS
        from research.approach import make_feet
        far = "puck_gap", "distance", "threat", "mate_gap"
        still = {**dict.fromkeys(FIELDS, 0.), **{k: 20. for k in FIELDS if k.endswith(far)}, "close_control": 1.,
                 "stamina": 1., "puck.ahead": 1.7, "puck.distance": 1.7, "own_goal.ahead": -50., "attack_ahead": 1.}
        memory = (0., 0., 0., 1., 0., 1., 0., 0.)                       # he looks straight up the ice and the puck is his
        for players in make_feet.FORMATS:
            inside, plain = (compile_brain(json.dumps(make_feet.named(f, players))) for f in ("inside", "none"))
            for hand in (1., -1.):
                for off, away, turns in ((.6, 30., True), (-.6, 30., False), (.6, 20., False), (.6, 46., False)):
                    seen = {**still, "hand": hand, "puck.right": -.9 * hand, "goal.distance": away,
                            "goal.right": away * sin(off) * hand, "goal.ahead": away * cos(off)}
                    with self.subTest(players=players, hand=hand, off=off, away=away):
                        now, before = inside.step(seen, memory), plain.step(seen, memory)
                        self.assertEqual(now.controls["strafe"] == hand, turns)     # the puck lies to the other side
                        if not turns:
                            self.assertEqual(now, before)

    def test_cradle_lines(self):
        for r in load("cradle_lines")["runs"].values():
            self.has("cradle_lines", "| {} | {:.0f}% [{:.0f}, {:.0f}] | {:.1f} | {:.1f} | {}, {} |".format(
                "{:.1f} [{:.1f}, {:.1f}]".format(*r["metres_per_second_held"]).replace("-", "−"), *r["share"], r["his"][0],
                r["mates"][0], r["shots"], r["against"]))

    def test_pond(self):
        page = (ROOT / "benchmarks" / "pond" / "README.md").read_text(encoding="utf-8")
        found = re.findall(r"\| (\w+ against \w+) \| Game .*\n\|  \| \*\*Pond 6\*\* \| ([\d.]+) \| ([\d.]+) \|", page)
        table = {r["pairing"]: r["pond_6"] for r in json.loads((ROOT / "benchmarks" / "pond" / "results.json").read_text(encoding="utf-8"))["big_table"]}
        self.assertEqual([name for name, *_ in found], list(table))
        for name, *control in found:
            for side, value in zip(("forward", "rival"), control):
                self.assertAlmostEqual(float(value), sum(s[side]["Control s/min"] for s in table[name]) / len(table[name]), delta=.11)

    def test_swing_menu(self):
        study = load("swing_menu")
        for r in study["rows"]:
            self.has("swing_menu", f"| {r['name']} | {r['on']} | {r['fast_on']} | {r['placed']} | "
                     + (f"{r['network_better']} / {r['network_worse']} |" if r["name"] != "Network" else "| |"))
        self.has("swing_menu", f"at random hits {study['any_swing']['on']:.1f}", *(
            f"{v['network']} of {v['starts']}" for v in study["distance"][1:]))

    def test_swing_menu_goals(self):
        found = json.loads((RESEARCH / "swing_menu" / "goals.json").read_text(encoding="utf-8"))
        for r in found["rows"]:
            self.has("swing_menu", f"| {r['name']} | {r['goals']} | {r['hard']} | "
                     + ("| |" if r["name"] == "Network" else f"{r['network_better']} / {r['network_worse']} |"))
        for r in found["touch"]:
            self.has("swing_menu", f"| {r['swings']} | {r['goals']:.0%} | {r['hard']:.0%} | {r['network']} | {r['network_early']} | {r['network_goals']} |")
        better, few = found["correction"], found["correction"]["few_starts"]
        self.has("swing_menu", "a gain of {} [{:.0f}, {:.0f}]".format(better["gain"], *better["interval"]),
                 f"with the early look gets {better['taught_with_the_early_look']}", f"it gets {min(better['mixed_up'])} to {max(better['mixed_up'])}",
                 f"With 20 starts it gets {min(few['20'])} to {max(few['20'])}", f"with 40 starts {min(few['40'])} to {max(few['40'])}",
                 "calls {early} of the 2,520 swings on target, and {goals} go in. Only {both} are the same".format(**found),
                 f"In {found['possible']} of the 105 starts")

    def test_goalie(self):
        report = load("goalie")
        house, people, drill = (report[k] for k in ("house", "people", "drill"))
        (near, near_shots), (goals, shots) = house["metres"][0], house["on_target"]
        shares = [r[0] / r[1] for r in people["metres"]]
        self.has("goalie", f"{near} of {near_shots} shots on target from less than 7 m, and {goals - near} of {shots - near_shots} from farther",
                 "{:.0%} go in from less than 7 m, {:.0%} from 7 to 16 m and {:.0%} from farther out".format(*shares),
                 "{} series with {:,} different films. In {} of them both goalies are house goalies".format(house["runs"], house["films"], house["goalies"] - house["films"]),
                 "Six of these {} goals went in off him".format(goals),
                 *(f"| {n} | {g} |" for g, n in house["metres"]),
                 "{} of {:,} hard shots on target went in, in {} human games".format(*people["on_target"][:2], people["games"]),
                 "{} of the {} goals in these games".format(people["on_target"][0], people["all_goals"]),
                 "The films have {} such crossings".format(house["late"]["crossings"]),
                 "The other {} goals came without one".format(house["goals_without_a_crossing"]))
        self.assertEqual((people["games"], house["shot_within_a_second"], house["goals_of_these"], house["off_him"]), (112, 2, 2, 6))
        for part, who in ((house, "House goalie, metres from the middle"), (people, "People's goalies")):
            at = {r["seconds"]: r["goalie"] for r in part["late"]["after"]}
            self.assertLess(at[.7], 0)
            self.has("goalie", f"| {who} | " + " | ".join(f"{at[s]:.1f}".replace("-", "−") for s in (0, .3, .5, .8)) + " |")
        for r in people["turn"]:
            for g, n, *_ in r["by_turn"]:
                self.has("goalie", f"{g} of {n}, {g / n:.0%}")

    def test_goalie_drill(self):
        beats, place, air = (load("goalie")["drill"][k] for k in ("beats", "place", "air"))
        for r in beats["beside_him"]:
            g, n = r["all"]
            self.has("goalie", f"{g} of {n}, {g / n:.0%}", " | ".join("{} of {}".format(*c) for c in r["low_middle_high"]) + " |")
        fast, slower = air["seen"][3], air["seen"][1]
        self.has("goalie", f"{beats['on_target']:,} shots on target", f"the {beats['close'][1]} from less than 8 m",
                 "the odds of a goal by {:.1f} [{:.1f}, {:.1f}]".format(*beats["odds_per_30_cm_higher"]),
                 "has {:.1f} times the odds of a softer one [{:.1f}, {:.1f}]".format(*beats["odds_when_hard"]),
                 f"still have {fast['after_03']:.1f} m/s after 0.3 seconds", f"30 to 35 still have {slower['after_03']:.1f}",
                 "In {faster_than_3:.0%} of the {pictures} close starts".format(**place["drill"]), "in {faster_than_3:.1%} of the pictures".format(**place["match"]),
                 f"{place['drill']['metres_out']:.1f} m instead of {place['match']['metres_out']:.1f} m",
                 f"{100 * air['off_after_a_quarter_second']['metres']:.0f} cm from its real place",
                 *("({out:.1f} and {per_sine:.1f})".format(**place[k]) for k in ("stands", "stands_when_the_puck_is_close")))
        for found, used in zip((air["slows"], air["brakes"], air["fast"], place["stands"]["out"], place["stands"]["per_sine"]), air["shipped"] + place["shipped"]):
            self.assertAlmostEqual(found / used, 1, delta=.03)

    def test_goalie_rule(self):
        rule, (goals, shots) = load("goalie")["house"]["rule"], load("goalie")["house"]["on_target"]
        for r, name in zip(rule["rows"], ("under 10%", "10 to 50%", "50% or more")):
            self.has("goalie", f"| {name} | {r['shots']} | {r['expected']:.1f} | {r['goals']} |")
        low, high = (f"{100 * v:+.0f}".replace("-", "−") for v in rule["ahead_of_distance"])
        self.has("goalie", f"| all | {shots} | {rule['expected']:.1f} | {goals} |", "{:.1f} more goals came than it expected [{:.1f}, {:.1f}]".format(*rule["more_came"]),
                 f"{rule['goal_above_save']:.0%} of the time, and {rule['distance_alone']:.0%} if we only look at the distance",
                 f"from just {rule['starts']} starts", f"[{low}, {high} points]")

    def test_last_ten_metres(self):
        report = load("last_ten_metres")
        people, ours = report["people"], report["ours"]
        cells = lambda v: f"{100 * v[0]:.0f}% [{100 * v[1]:.0f}, {100 * v[2]:.0f}]"
        away = lambda v: f"{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]".replace("-", "−")
        round_ = lambda v: f"{whole(v[0])} [{v[1]:.0f}, {v[2]:.0f}]".replace("-", "−")
        carries = [people["carrying"]["all"]] + [ours[k]["carrying"] for k in ("all matches", "Flow", "all drills")]
        rows = [f"| {title} | " + " | ".join(form(c) for c in some) + end for title, form, some, end in (
            ("Carries", lambda c: f"{c['carries']:,}", carries, " |"), ("End in a shot", lambda c: cells(c["ends"]["shot"]), carries, " |"),
            ("A rival takes the puck", lambda c: cells(c["ends"]["rival"]), carries[:3], " | |"), ("Speed, m/s", lambda c: f"{c['speed'][0]:.1f}", carries, " |"),
            ("Toward the net, m/s", lambda c: f"{c['toward'][0]:.1f}", carries, " |"),
            ("The blade changes sides, times a second", lambda c: f"{c['blade_changes'][0]:.1f}", carries, " |"))]
        rows += [f"| {title} | " + " | ".join("{} of {}, {:.0%}".format(*c[:2], c[0] / c[1]) for c in pair) + " |" for title, *pair in zip(
            ("under 0.5 m", "0.5 to 0.75 m", "0.75 to 1 m", "1 to 1.5 m", "1.5 m or more"), people["off"]["all"], ours["all drills"]["off"])]
        rows += [f"| {title} | {r['shots']} | {r['off'][0] / r['off'][1]:.0%} | "
                 + "{} of {}, {:.0%} |".format(*r["goals"][:2], r["goals"][0] / r["goals"][1]) for title, r in zip(
            ("stays on its side", "goes one way", "goes there and back"), people["last"]["table"])]
        advice = ("shoots within half a second after the puck crossed the middle", "shoots high, 0.8 m or more", "shoots 0.75 m or more past the goalie",
                  "shoots high and past the goalie", "shoots low at the goalie", "shoots without a wind-up", "makes the goalie push twice",
                  "has a goalie with less than half a tank", "turns the puck round twice", "pulls it to the middle from a sharp angle", "shoots at the far post",
                  "slides in the last second", "has the puck in front, not beside him", "keeps the stick quiet", "comes from behind the net")
        for name, v in zip(advice, people["sayings"].values(), strict=True):
            (goal, goals), (save, saves) = v["before goals"][:2], v["before saves"][:2]
            word = ("holds" if v["same place"][0] > 0 else "bad idea") if v["holds"] else "leans" if v["leans"] else "nothing"
            rows.append(f"| {name} | {goal / goals:.0%} | {save / saves:.0%} | {round_(v['same place'])} | {word} |")
        far, near = ([sum(c[i] for c in part) for i in (0, 1)] for part in (people["off"]["all"][2:], people["off"]["all"][:2]))
        turn, spot = people["habits"]["goal per shot on target"]["points"]["turn .5"], people["spot"]
        back = people["last"]
        self.has("last_ten_metres", *rows, f"There are {carries[0]['carries']:,} of them in {people['games']} human games",
                 f"From 0.75 metres on, {far[0] / far[1]:.0%} of the shots on target score, below that {near[0] / near[1]:.0%}",
                 f"went with {away(turn['find']).replace(' ', ' points ', 1)} in packs 1 to 8, but {away(turn['check'])} in packs 9 to 11",
                 f"people still shoot in {cells(people['carrying']['a rival within 3 m']['ends']['shot']).replace('%', '% of the carries')}",
                 f"We compared {spot['carries']} carries", f"lost the puck less often, {away(spot['lost']['points']['speed'][0]).replace(' ', ' points ', 1)}",
                 f"scored more often, {away(spot['goal']['points']['speed'][0])}",
                 f"{away(spot['lost']['points']['blade_changes'][0])} for losses, {away(spot['goal']['points']['blade_changes'][0])} for goals",
                 "worth {:+.0f} points for the goalie being off [{:.0f}, {:.0f}]".format(*back["all"]["off"][1]),
                 "{:+.0f} for goals [{:.0f}, {:.0f}]".format(*back["all"]["goals"][1]),
                 f"In packs 9 to 11 alone the goals are {round_(back['packs 9 to 11']['goals'][1])}",
                 "We looked at {} habits of the last second".format(people["habits"]["looked at"]),
                 "luck alone gives {}".format(people["habits"]["goal per shot on target"]["by_luck"]),
                 "{} of the {} goals from here were not on their way".format(people["goals_inside"] - far[0] - near[0], people["goals_inside"]),
                 "gave only {} shots on target from here".format(ours["all matches"]["on_target"]),
                 "comes from {} shots in the drills".format(sum(c[1] for c in ours["all drills"]["off"])))
        self.assertEqual(len(people["habits"]["goal per shot on target"]["holds"]), 5)
        both = people["worth"], ours["all drills"]["worth"]
        self.has("last_ten_metres", "| The rule knows | People's goalies, {} shots | House goalie, {} shots |".format(*(w["shots"] for w in both)),
                 *("| {} | {:.0%} | {:.0%} |".format(title, *(w["pairs"][k] for w in both)) for title, k in zip(
                     ("Distance and angle", "and how far the goalie is off his line", "and the speed of the shot", "and where it goes"), both[0]["pairs"])))

    @skipUnless(find_spec("numpy"), "needs NumPy")
    def test_a_made_up_shot_in_the_last_ten_metres(self):
        """He comes in on the left, pulls the puck across the middle in half a second and shoots high past a goalie who stays behind."""
        import numpy as np
        from research.last_ten_metres.measure import carry_rows, clip_of, shot_rows
        from research.last_ten_metres.sayings import facts
        from research.last_ten_metres.shots import NET
        n, leaves, t = 60, 45, np.arange(60) / 30
        puck, body = np.zeros((n, 6)), np.zeros((n, 10, 13))
        body[:, :, 1], body[:, :, 5], body[:, :, 6] = -30, 1, 1
        body[:, :, 0] = body[:, :, 7] = np.arange(10) * 3 - 14
        body[:, :, 9] = -30
        body[:, 9, 0], body[:, 9, 1], body[:, 9, 7:10] = -.8, NET - 1.5, (-.8, .1, NET - 2)
        x = np.interp(t, [0, (leaves - 16) / 30, (leaves - 1) / 30], [-1.5, -1.5, 1.5])
        puck[:, 0], puck[:, 2], puck[:, 1] = x, NET - 5 - (t[leaves] - t) * 4, .05
        puck[1:, 3], puck[:, 5] = np.diff(x) * 30, 4
        body[:, 0, 0], body[:, 0, 1], body[:, 0, 3], body[:, 0, 7:10] = 0, puck[:, 2] - 1.2, 4, puck[:, :3] + (0, 0, -.1)
        go = np.arange(n - leaves - 1) / 30
        end = np.array([.6, 1., NET])
        way = end - puck[leaves, :3]
        time = np.linalg.norm(way) / 25
        speed = way / time + (0, 4.905 * time, 0)
        puck[leaves + 1:, :3] = puck[leaves, :3] + speed * go[:, None] - np.array([0, 4.905, 0]) * go[:, None] ** 2 + speed / 30
        puck[leaves + 1:, 3:6] = speed
        touch = np.zeros((n, 10, 2), int)
        touch[:leaves + 1, 0, 0], touch[leaves, 0, 1] = 1, 1
        clip = clip_of(puck, body, touch, np.ones(10), won=1)
        (shot,) = shot_rows(clip, 1)
        self.assertTrue(shot["on"] and shot["goal"] and shot["hard"])
        self.assertAlmostEqual(shot["metres"], np.hypot(1.5, 5), delta=.05)
        self.assertTrue(shot["blade_changes .5"] == 0 and shot["goalie_line"] < -.75 and shot["late"] > .75)
        about = facts(clip, 1, clip.shots[1][0])
        self.assertTrue(about["crossed"] < .5 and about["past"] > .75 and about["turns"] == 0)
        (carry,) = carry_rows(clip, 1)
        self.assertTrue(carry["goal"] and carry["actor"] == 0)
        self.assertEqual(list(shot_rows(clip, -1)), [])

    @skipUnless(find_spec("numpy"), "needs NumPy")
    def test_the_rule_never_saw_the_game_that_it_foresees(self):
        import numpy as np
        from research.last_ten_metres.worth import foreseen, pairs
        rng = np.random.default_rng(1)
        game, luck = np.repeat(np.arange(40), 50), rng.normal(size=2000)
        goal = (rng.random(2000) < 1 / (1 + np.exp(-2 * luck))).astype(float)
        good, blind = pairs(foreseen(luck[:, None], goal, game), goal), pairs(foreseen(rng.normal(size=(2000, 1)), goal, game), goal)
        self.assertTrue(good > .8 and .4 < blind < .6)

    def test_pass_moments(self):
        r = load("pass_moments")
        cell = lambda v: "{:.0f}% [{:.0f}, {:.0f}]".format(*v)
        worth = lambda v: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*v).replace("-", "−")
        for name, zones in (("people", r["people"]["zones"]), ("house_player", r["house_player"]["zones"][2:])):
            self.has("pass_moments", f"{r[name]['passes']:,} passes, {{:.1f}}% [{{:.1f}}, {{:.1f}}]".format(*r[name]['arrived']), f"{r[name]['games']} ")
            for z in zones:
                a, b = z["passed"], z["kept"]
                self.has("pass_moments", f"| {z['from']} to {z['to']} m | {a['moments']:,} | " + " | ".join(
                    (cell(a["ours"]), cell(a["shot"]), worth(a["came"]), cell(b["ours"]), cell(b["shot"]), worth(b["came"]))) + " |")
        for name, (people, house) in r["left_out"].items():
            self.has("pass_moments", f"| {name} | {people} | {house} |")
        for key in ("closed_test", "unread_later"):
            v = r[key]["this_mate"]
            self.has("pass_moments", f"| {v['hit']}% | {v['luck']}% | {v['times']} | {worth(r[key]['brought_more'])} |")
        for v in r["rink"]:
            who = {"part": "by the part", "lot": "by lot"}[v["moments"]]
            self.has("pass_moments", f"| {v['stroke']} | {who} | {v['begun']} | {v['left']} | {v['arrived']} | {v['turn']}° | {worth(v['worth'])} |")
        v = r["straight"]
        self.has("pass_moments", f"Of {v['begun']} begun passes {v['straight']} left", f"{v['came']} of these came to the mate, of the other {v['begun'] - v['straight']} only {v['others_came']}")

    def test_pass_across(self):
        people, teams, house = (load("pass_across")[k] for k in ("people", "our_teams", "house_goalie"))
        for name, r in people["before"].items():
            if name in ("carried a second or more", "pass across", "another pass"):
                goal, net, went = r["goal"], r["on_net"], r["goal_on_net"]
                self.has("pass_across", "{:,} | {:.1%} [{:.1f}, {:.1f}] | {:.1%} | {:.1%} [{:.1f}, {:.1f}] | {:.1f} | {:.2f} m |".format(
                    r["shots"], goal[0], *(100 * v for v in goal[1:]), net[0], went[0], *(100 * v for v in went[1:]), r["metres"], r["goalie_off"]))
        for key, end in (("goal", "points per shot"), ("on_net", "points")):
            more, low, high = (whole(100 * v) for v in people["same_place"][key]["more"])
            self.has("pass_across", f"{more} {end} [{low}, {high}]")
        self.has("pass_across", f"{people['shots']:,} hard shots", f"{people['open_mate']['moments']} such moments")
        still = house["at rest"]
        self.has("pass_across", "| {:.1f} m | {:.0%} | | | {:.0%} |".format(still["late"], still["all_ten"][0], still["best_one"][0]))
        for speed in (8, 12, 18):
            at_once, soon, later = (house[f"{speed} m/s, {wait} s"] for wait in (0.0, 0.2, 0.5))
            self.has("pass_across", "| {} m/s | {:.1f} m | {:.0%} | {:.0%} | {:.0%} | {:.0%} |".format(
                speed, at_once["late"], *(r["all_ten"][0] for r in (at_once, soon, later)), at_once["best_one"][0]))
        five, few = teams["five a side"], teams["two and three a side"]
        self.has("pass_across", f"{five['shifts'] + few['shifts']} shifts", f"{five['minutes'] + few['minutes']:.0f} minutes", f"{five['across'] + few['across']} clean passes across",
                 f"{five['forward_then']['within_10_m']:.0%} of the time in five a side", f"{five['forward_then']['farther_than_20_m']:.0%} of the time")

    @skipUnless(find_spec("numpy"), "needs NumPy")
    def test_more_starts(self):
        from research.more_starts import rebuild
        top = next(r for r in rebuild.errors() if r["what"].startswith("Top of the stick"))
        self.assertTrue(2 <= top["play_middle"] <= top["launch_middle"] <= 3)
        self.has("more_starts", f"at worst {int(max(top['launch_worst'], top['play_worst']))}")

    def test_pocket_three(self):
        from phl_brains import compile_brain
        from research.pocket_three import make_pocket_three as make
        for brain in (make.carry(), make.lend()):
            self.assertLessEqual(make.pocket.nodes(brain), 512)
            compile_brain(json.dumps(brain))
        table = load("pocket_three")["swings and decisions by distance: in front, 45 to 90 degrees, the rest"]
        self.has("pocket_three", *(f"| {name} | " + " | ".join(f"{a} of {b}" for a, b in cells) + " |" for name, cells in table.items()))

    def test_published_brains_match_their_scripts(self):
        from research.cradle import make_cradle
        from research.cradle_lines import make_cradle_lines
        from research.line_pickup import make_lines
        gather = json.loads((ROOT / "examples/gather.brain.json").read_text(encoding="utf-8"))
        for study, name, brain in (("cradle", "cradle", make_cradle.build(gather)),
                                   ("line_pickup", "gather-lines", make_lines.build(gather, "Gather Lines", True)),
                                   ("cradle_lines", "cradle-lines", make_cradle_lines.build(gather))):
            published = json.loads((RESEARCH / study / f"{name}.brain.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(json.dumps(brain)), published, name)


if __name__ == "__main__":
    main()
