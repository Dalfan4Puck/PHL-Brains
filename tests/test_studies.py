"""The tables of the newest studies come from their results, and their brains from their scripts."""
from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, main, skipUnless
import json
import re

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"


def load(study):
    return json.loads((RESEARCH / study / "results.json").read_text(encoding="utf-8"))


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

    @skipUnless(find_spec("numpy"), "needs NumPy")
    def test_more_starts(self):
        from research.more_starts import rebuild
        top = next(r for r in rebuild.errors() if r["what"].startswith("Top of the stick"))
        self.assertTrue(2 <= top["play_middle"] <= top["launch_middle"] <= 3)
        self.has("more_starts", f"at worst {int(max(top['launch_worst'], top['play_worst']))}")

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
