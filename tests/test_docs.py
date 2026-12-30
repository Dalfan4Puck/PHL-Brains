"""Numbers on the main pages must come from the saved results.

Each check builds the sentence or table row from the data and looks for it on
the page. If one fails, a result changed or somebody edited a number by hand.
"""
from pathlib import Path
from unittest import TestCase, main
import json
import re

from phl_brains import evidence

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def page(name):
    return " ".join((ROOT / name).read_text(encoding="utf-8").split())


def signed(x):
    return f"{x:.2f}".replace("-", "−")


def starts_won(base, trial):
    """On how many starts the first forward has the puck longer in the trial, both colors together."""
    before, after = ({p["start"]: p["controlTicks"][0] for p in run["summary"]["pairs"]} for run in (base, trial))
    return sum(after[start] > before[start] for start in before)


def cells(name, first):
    """The numbers of one table row, found by its first cell."""
    row = next(x for x in (ROOT / name).read_text(encoding="utf-8").splitlines() if x.startswith(f"| {first} |"))
    return [int(x.replace(",", "")) for x in row.split("|")[2:-1]]


def shifts(*films):
    """All recorded shifts in some film pages of docs/. Our side is slots 0 to 3 in the first shift, 5 to 8 in the next, and so on."""
    for name in films:
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        yield from enumerate(json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)[1])["legs"])


def totals(*films):
    """How many shifts, their seconds, and for both sides, ours first: seconds with the puck, passes, shots, goals."""
    n = frames = 0
    puck, passes, shots, goals = ([0, 0] for _ in range(4))
    for i, leg in shifts(*films):
        n, frames = n + 1, frames + leg["frames"]
        for side, first in enumerate((0, 5) if i % 2 == 0 else (5, 0)):
            for m in filter(None, leg["metrics"][first:first + 4]):
                puck[side] += m["controlTicks"] / 100
                passes[side] += m["transfers"]
                shots[side] += m["shots"]
        if leg["goal"]:
            goals[(leg["goal"] > 0) != (i % 2 == 0)] += 1
    return n, frames / 30, puck, passes, shots, goals


class DocsTest(TestCase):
    def has(self, name, *parts):
        text = page(name)
        for part in parts:
            with self.subTest(page=name, text=part):
                self.assertIn(part, text)

    def test_published_match(self):
        dev, test = (load(f"progress/runs/s5-{name}.json") for name in ("dev", "test"))
        def row(show):
            return " | ".join(show(run["summary"]) for run in (dev, test))
        def both(form, *path):
            def show(s):
                pair = [s["common"][i] for i in (0, 1)]
                for key in path:
                    pair = [x[key] for x in pair]
                return " / ".join(form.format(x) for x in pair)
            return show
        self.has("BENCHMARK.md",
                 f"| Edge against Rush, 5v5 | Development, {len(dev['legs'])} shifts | Public test, {len(test['legs'])} shifts |",
                 "| Goals | " + row(lambda s: "{}–{}".format(*s["goals"])) + " |",
                 "| Time in control | " + row(both("{:.1%}", "rates", "control")) + " |",
                 "| Shots on target | " + row(both("{}", "counts", "targets")) + " |")
        self.has("CHALLENGE.md", "outscored Rush's {}–{} over {} shifts".format(*test["summary"]["goals"], len(test["legs"])))

    def test_learned_skater(self):
        edge, gather = (load(f"progress/runs/{name}-duel.json") for name in ("edge", "gather"))
        self.has("BENCHMARK.md", "| Forward in control | {:.1%} | {:.1%} |".format(
                     *(run["summary"]["common"][0]["rates"]["control"] for run in (edge, gather))),
                 "| Goals | {}–{} | {}–{} |".format(*edge["summary"]["goals"], *gather["summary"]["goals"]),
                 "| Shots on target | {} of {} | {} of {} |".format(*(
                     run["summary"]["forwards"][0][key] for run in (edge, gather) for key in ("targets", "shots"))))
        rows = [line.split("|") for line in (ROOT / "progress/recovery.md").read_text(encoding="utf-8").splitlines()]
        first = {run["spec"]["brains"][0][:10]: run for run in (edge, gather)}
        races = {}
        for cells in rows:
            if len(cells) == 12 and cells[1].strip() in first:
                races.setdefault(cells[1].strip(), (cells[7].strip(), cells[5].strip()))
        mine, theirs = (races[run["spec"]["brains"][0][:10]] for run in (gather, edge))
        self.has("BENCHMARK.md", "| First to the puck, by approach | {} of {} | {} of {} |".format(*theirs, *mine))
        self.has("examples/README.md", *("{:.0%} of the time ({} of {})".format(int(a) / int(b), a, b) for a, b in (mine, theirs)))
        self.has("BENCHMARK.md", "is positive in {} of 18 starts".format(starts_won(edge, gather)))

    def test_zero_line(self):
        """The table on the front page: the house player and Link, alone and with teammates."""
        house, link = ([totals(f"drive/{x}.html") for x in names] for names in
                       (("stock-1v1", "stock-5v5"), ("link-duel", "link-team")))
        for alone, team in (house, link):
            self.assertEqual(alone[0], team[0])
        score = "{} goals to {}".format
        self.has("README.md", f"The films call it Outlet | {house[0][0]} | Loses the puck: has it {house[0][2][0]:.0f} seconds, our bot Gather {house[0][2][1]:.0f} |",
                 "{} passes, {} goal to {} |".format(house[1][3][0], *house[1][5]),
                 f"| {link[0][0]} | **Keeps the puck:** has it {link[0][2][0]:.0f} seconds, the house player {link[0][2][1]:.0f}."
                 " {} goal to {} |".format(*link[0][5]),
                 "{} passes, the house team {}. ".format(*link[1][3]) + score(*link[1][5]),
                 "{} goals to {}, and `Forward control` {:.2f} s to {:.2f} s".format(*house[0][5], *house[0][2]))
        self.has("CHALLENGE.md", "the team passed {} times. The house team passed {} times".format(*link[1][3]))
        four = next(x for x in page("research/teamplay/STOCK.md").split("| 4v1 |")[1:]).split("|")[0].strip()
        self.assertEqual(four, "0 / 0")
        self.has("research/teamplay/STOCK.md", f"over {house[0][0]} shifts")
        self.has("README.md", "With four against one none of the older ones [scored in six minutes]")

    def test_players(self):
        """The page of the older bots compares them against the same opponent, from the recorded shifts."""
        rows = [re.sub(r"\]\([^)]*\)|[*\[]", "", x) for x in (ROOT / "examples/README.md").read_text(encoding="utf-8").splitlines()]
        for name, films in {"The house player, without any brain of ours": ["drive/stock-1v1.html"],
                            "Flow, three versions": [f"drive/flow-{x}.html" for x in ("smooth", "active", "snap")],
                            "Drive": ["drive/games.html"], "Pocket 2": ["entries/pocket-two.html"],
                            "Cradle": ["film/cradle-gather.html", "film/cradle-test.html"]}.items():
            n, seconds, puck, _, *pairs = totals(*films)
            pairs.insert(0, [round(60 * x / seconds) for x in puck])
            with self.subTest(player=name):
                self.assertIn(" | ".join([f"| {name}", str(n), *("{} – {}".format(*x) for x in pairs)]) + " |", rows)
        edge, lines = (load(f"progress/runs/{x}-test.json") for x in ("s5", "lines"))
        self.assertEqual(len(edge["legs"]), len(lines["legs"]))
        self.has("examples/README.md", "with Edge the team had {} – {} goals in {} matches, with Gather Lines {} – {}".format(
            *edge["summary"]["goals"], len(edge["legs"]), *lines["summary"]["goals"]))

    def test_attacks(self):
        text = (ROOT / "docs/flight/runs.js").read_text(encoding="utf-8")
        attacks = json.loads(text[text.index("["):text.rindex("]") + 1])
        drive, finish = (sum(x["arms"][i]["goal"] >= 0 for x in attacks) for i in range(2))
        self.has("examples/README.md", f"{len(attacks)} attacks each: Drive scored {drive} times, Finish {finish} times")
        lost = cells("research/flight/ATTACK.md", "No swing or goal, ended before 3 s")[2]
        moments, _, _, _, _, chosen, open_ = cells("research/flight/GOALIE.md", "Drive decisions")
        self.has("CHALLENGE.md", f"lost it first in {lost} of [{len(attacks)} attacks]",
                 f"In {open_} of [{moments} moments](research/flight/GOALIE.md) one of 16 shots beat the goalie. Our bot chose it {chosen} times")

    def test_sample_sizes(self):
        study = load("research/sample_size/results.json")
        need = evidence.measure_needs(.6, evidence.goal_chance())
        rows = {name: (low, high) for name, low, high in need}
        titles = {"On-frame paths": "Shots on frame", "Hard shot attempts": "Hard shot attempts",
                  "Completed passes": "Completed passes", "Retained handles": "Retained handles",
                  "Control time (frames)": "Time in control"}
        for name, title in titles.items():
            low, high = rows[name]
            self.has("research/sample_size/README.md", f"| {title} | {low:,} to {high:,} |")
            whole, rest = (study["measures"][name][k] for k in
                           ("link_to_goals_whole_game", "link_to_goals_without_the_last_seconds"))
            self.has("research/sample_size/README.md", "| {} | {} [{}, {}] | {} [{}, {}] |".format(
                title, *map(signed, whole), *map(signed, rest)))
        self.has("research/sample_size/README.md",
                 f"{study['goals']} goals in {study['minutes']:,.0f} minutes",
                 f"{study['windows']:,} separate windows",
                 f"in {study['best_of_six_false_alarms']['promising_12_shifts']:.0%} of 12-shift runs",
                 f"in {study['best_of_six_false_alarms']['supported_36_shifts']:.0%} of 36-shift runs")

    def test_label_study(self):
        study = load("research/labels/results.json")
        first, other = study["first 12 games"], study["other 108 games"]
        for row, (part, whole) in {"Detected passes that contacts support": ("supported", "passes"),
                                   "Transfers found, both players on the puck for 0.1 s": ("strict found", "strict"),
                                   "Transfers found, any touch": ("loose found", "loose")}.items():
            self.has("research/labels/README.md", "| {} | {} | {} |".format(
                row, *(f"{s[part]:,} of {s[whole]:,} ({s[part] / s[whole]:.0%})" for s in (first, other))))
        self.has("CHALLENGE.md", "today's {:.0%} and {:.0%}".format(
            other["supported"] / other["passes"], other["strict found"] / other["strict"]))

    def test_repeat_study(self):
        rows = load("research/one_repeat/results.json")
        split = [r for r in rows if r["first_different_frame"] is not None]
        same = len(rows) - len(split)
        self.assertEqual(len(split), 2)
        self.has("research/README.md", f"{same} of {len(rows)} repeated shifts match")
        self.has("BENCHMARK.md", f"[{len(rows)} published repeats]", f"{same} matched")
        self.has("research/one_repeat/README.md", f"found {len(rows)} shifts", f"In {same} of them")
        for r in split:
            self.has("research/one_repeat/README.md", "| {}, Edge in blue | {:.2f} s | {:.2f} m apart |".format(
                r["start"], r["first_different_second"], r["puck_apart_at_end_m"]))

    def test_danger_study(self):
        from research.danger.danger import score
        rounded = []
        for name in ("s5-dev", "s5-test"):
            rows = score(ROOT / f"progress/runs/{name}.json.gz")
            made, against = (sum(row[i] for row in rows) for i in (1, 2))
            self.has("research/danger/README.md", f"| {made:.2f} to {against:.2f} |")
            rounded.append(f"{made:.1f} / {against:.1f}")
        self.has("BENCHMARK.md", "in expected goals | " + " | ".join(rounded) + " |")
        with self.assertRaises(ValueError):
            score(ROOT / "progress/runs/ladder-4v4.json.gz")

    def test_race_line_study(self):
        pair = load("research/race_line/more_games.recent.json")["overall"]
        old, new = pair["reference"], pair["candidate"]
        self.has("research/race_line/README.md", f"from {old['clean']} to {new['clean']} of {new['n']}",
                 f"gained {pair['gained']} clean arrivals and lost {pair['lost']}",
                 f"grew by {pair['delta_m']:.3f} m")


if __name__ == "__main__":
    main()
