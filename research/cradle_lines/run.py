"""What does a team get out of a forward? Control, metres toward the net and shots, for whole teams.

Needs numpy and the published runs. Takes a few seconds.
Run python -m research.cradle_lines.run from the repository root. Add runs of your own, for example
python -m research.cradle_lines.run local/review/cradle-lines-2v2-g
"""
from pathlib import Path
import json
import sys

import numpy as np

from research.up_ice.run import HZ, RUNS, carries, shifts

HERE = Path(__file__).resolve().parent
PUBLISHED = {"team-2v2-g": "Edge", "lines-rush": "Gather Lines", "cradle-lines": "Cradle Lines",
             "s5-dev": "Edge", "lines-full": "Gather Lines", "cradle-full": "Cradle Lines"}
DRAWS = 4000


def rows(path):
    """One row for each shift. First seconds of control by him, his teammates and the rivals. Then seconds held and metres
    gained by the team and by him alone, shots for and against, and the length."""
    path = Path(str(path).removesuffix(".gz").removesuffix(".json"))
    legs = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))["legs"]
    out = []
    for leg, (start, film, roles, me) in zip(legs, shifts(path)):
        x = film / 100
        people = x[:, 3:].reshape(len(x), 10, 4)
        skater = (roles == 1) | (roles == 2)
        found = carries(x[:, :3], people[..., :2], people[..., 2:], skater)
        ours = found[found[:, 0] // 5 == me // 5]
        his = ours[ours[:, 0] == me]

        def total(slots, key):
            return sum(leg["metrics"][i][key] for i in slots if skater[i])

        mates, rivals = range(me + 1, me + 5), range(5 - me, 10 - me)
        control = [total(who, "controlTicks") / 100 for who in ([me], mates, rivals)]
        carried = [ours[:, 1].sum(), ours[:, 2].sum(), his[:, 1].sum(), his[:, 2].sum()]
        shots = [total([me, *mates], "shots"), total(rivals, "shots")]
        out.append((start, (*control, *carried, *shots, len(film) / HZ)))
    return out


def by_start(shifts_of_run):
    """The sums of each start, and those of redrawn whole starts. The first row is the run itself."""
    starts = sorted({s for s, _ in shifts_of_run})
    each = np.array([np.sum([v for s, v in shifts_of_run if s == name], 0) for name in starts])
    draw = each[np.random.default_rng(0).integers(len(each), size=(DRAWS, len(each)))].sum(1)
    return starts, each, np.concatenate([each.sum(0)[None], draw])


def summary(shifts_of_run):
    """The numbers of the run, with 95% intervals from redrawing whole starts."""
    starts, each, both = by_start(shifts_of_run)

    def cell(top, bottom, k=1.0):
        a, b = both[:, top].sum(1), both[:, bottom].sum(1)
        v = k * a / np.maximum(b, 1e-9)
        return [round(float(w), 2) for w in (v[0], *np.quantile(v[1:], (.025, .975)))]

    return dict(shifts=len(shifts_of_run), starts=len(starts), metres_per_second_held=cell([4], [3]),
                his_metres_per_second_held=cell([6], [5]), share=cell([0, 1], [0, 1, 2], 100),
                control=cell([0, 1], [9], 60), his=cell([0], [9], 60), mates=cell([1], [9], 60), rivals=cell([2], [9], 60),
                shots=int(each[:, 7].sum()), against=int(each[:, 8].sum()))


def change(new, old):
    """The first run minus the second on the same starts, with 95% intervals from redrawing whole starts."""
    (starts, _, a), (same, _, b) = by_start(new), by_start(old)
    assert starts == same

    def cell(top, bottom, k=1.0):
        v = np.subtract(*(k * x[:, top].sum(1) / np.maximum(x[:, bottom].sum(1), 1e-9) for x in (a, b)))
        return [round(float(w), 2) for w in (v[0], *np.quantile(v[1:], (.025, .975)))]

    return dict(metres_per_second_held=cell([4], [3]), share=cell([0, 1], [0, 1, 2], 100), control=cell([0, 1], [9], 60))


def show(name, r):
    def cell(v):
        return "{:.1f} [{:.1f}, {:.1f}]".format(*v)
    print(f"{name}: {r['shifts']} shifts, {r['starts']} starts\n"
          f"  team, metres closer per second held {cell(r['metres_per_second_held'])}, he alone {cell(r['his_metres_per_second_held'])}\n"
          f"  team share of control {cell(r['share'])} %\n  seconds per minute: team {cell(r['control'])}, "
          f"he {cell(r['his'])}, mates {cell(r['mates'])}, rivals {cell(r['rivals'])}\n  shots {r['shots']}, against {r['against']}")


def main():
    if sys.argv[1:]:
        for path in sys.argv[1:]:
            show(Path(path).name, summary(rows(path)))
        return
    report = {name: dict(forward=forward, **summary(rows(RUNS / name))) for name, forward in PUBLISHED.items()}
    pairs = {"2v2": ("cradle-lines", ("lines-rush", "team-2v2-g")), "5v5": ("cradle-full", ("lines-full", "s5-dev"))}
    changes = {f"{PUBLISHED[name]}, {mode}": change(rows(RUNS / ours), rows(RUNS / name))
               for mode, (ours, others) in pairs.items() for name in others}
    (HERE / "results.json").write_text(json.dumps(dict(runs=report, cradle_lines_minus=changes), indent=1) + "\n", encoding="utf-8")
    for name, r in report.items():
        show(f"{r['forward']}, {name}", r)
    for name, r in changes.items():
        print(f"Cradle Lines minus {name}:", {k: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*v) for k, v in r.items()})


if __name__ == "__main__":
    main()
