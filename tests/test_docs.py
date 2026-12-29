"""Numbers on the main pages must come from the saved results.

Each check builds the sentence or table row from the data and looks for it on
the page. If one fails, a result changed or somebody edited a number by hand.
"""
from pathlib import Path
from unittest import TestCase, main
import json

from phl_brains import evidence

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def page(name):
    return " ".join((ROOT / name).read_text(encoding="utf-8").split())


def signed(x):
    return f"{x:.2f}".replace("-", "−")


class DocsTest(TestCase):
    def has(self, name, *parts):
        text = page(name)
        for part in parts:
            with self.subTest(page=name, text=part):
                self.assertIn(part, text)

    def test_published_match(self):
        run = load("progress/runs/s5-dev.json")
        edge, rush = run["summary"]["common"]
        goals = "{}–{}".format(*run["summary"]["goals"])
        shifts = len(run["legs"])
        self.has("README.md", f"tied {goals} over {shifts} shifts")
        self.has("CHALLENGE.md", f"tied {goals} over {shifts} shifts")
        self.has("BENCHMARK.md", f"Edge against Rush, {shifts} development shifts",
                 "| Goals | {} | {} |".format(*run["summary"]["goals"]),
                 "| Time in control | {:.1%} | {:.1%} |".format(edge["rates"]["control"], rush["rates"]["control"]),
                 "| Shots on target | {} | {} |".format(edge["counts"]["targets"], rush["counts"]["targets"]))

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
        red, blue = load("research/one_repeat/results.json")
        self.assertIsNone(blue["first_different_frame"])
        self.has("research/one_repeat/README.md", "| Red | {} s | {} s | {} m |".format(
            red["first_different_second"], red["seconds_until_pucks_are_1_m_apart"], red["puck_apart_at_end_m"]))
        self.has("research/README.md", f"split after {red['first_different_second']} seconds")

    def test_race_line_study(self):
        pair = load("research/race_line/more_games.recent.json")["overall"]
        old, new = pair["reference"], pair["candidate"]
        self.has("research/race_line/README.md", f"from {old['clean']} to {new['clean']} of {new['n']}",
                 f"gained {pair['gained']} clean arrivals and lost {pair['lost']}",
                 f"grew by {pair['delta_m']:.3f} m")


if __name__ == "__main__":
    main()
