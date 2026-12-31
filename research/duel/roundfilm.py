"""Watch a matched greedy practice, including holds as well as turnovers."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from . import rounds, film


def cases(folder, arm, partial=False):
    table = rounds.summary(folder, partial=partial)
    if not 1 <= arm < len(table["all"]):
        raise ValueError("Invalid player")
    seat = table["meta"]["seat"]
    items = []
    for f in sorted(folder.glob("part-*/????-*/report.json")):
        data = json.loads(f.read_bytes())
        pair = [data["rows"][i] for i in (0, arm)]
        k = data["key"]
        shift = pair[1]["outcome"] - pair[0]["outcome"]
        items.append(
            dict(
                key=k,
                move=shift,
                first=pair[1]["prefix"]["decision"],
                paired=k not in table["early"],
                path=f.parent,
                rows=pair,
            )
        )
    return seat, sorted(items, key=lambda item: (-item["move"], item["key"]))


def export(folder, arm, dest, labels, partial=False):
    seat, items = cases(folder, arm, partial)
    manifests = [{}, {}]
    roots = [dest / "before", dest / "after"]
    for path in roots:
        path.mkdir(parents=True, exist_ok=False)
    for item in items:
        k = item["key"]
        for which, source in enumerate((0, arm)):
            branch = item["path"] / str(source)
            info = json.loads((branch / "list.json").read_bytes())
            if set(info) != {k} or info[k]["initial"] != item["rows"][which]["initial"]:
                raise ValueError("Wrong film")
            if not item["paired"]:
                continue
            manifests[which][k] = info[k]
            file = k + ".txt"
            with (roots[which] / file).open("xb") as f:
                f.write((branch / file).read_bytes())
    for root, info in zip(roots, manifests):
        with (root / "list.json").open("x") as f:
            json.dump(info, f)
    if len(labels) != 2:
        raise ValueError("Expected two series names")
    return seat, [i for i in items if i["paired"]], roots


def points(seat, items):
    if not items:
        raise ValueError("No matched practice")
    top = items[0]
    bottom = items[-1]
    picked = [top, bottom] if top is not bottom else [top]
    examples = []
    for c in picked:
        a, b = [u[seat] for u in c["rows"]]
        at = c["first"] / 30
        colour = c["key"].split("-")[1].title()
        if seat == "defender":
            colour = "Blue" if colour == "Red" else "Red"
        examples.append(
            dict(
                key=c["key"],
                role="defending" if seat == "defender" else "attacking",
                series=0,
                jump=max(0, round(at - 0.32, 2)),
                title=f"{colour} · margin {c['move'] / 100:+.2f} s",
                note=(
                    f"Watch {colour} on the right. Control goes from {a['control'] / 100:.2f} s to "
                    f"{b['control'] / 100:.2f} s. The rival goes from {a['attackingTime'] / 100:.2f} s "
                    f"to {b['attackingTime'] / 100:.2f} s. The margin includes both changes."
                ),
            )
        )
    return examples


def build(a):
    with TemporaryDirectory(dir=a.dest.parent) as name:
        tmp = Path(name)
        seat, items, paths = export(a.folder, a.arm, tmp, a.labels, a.partial)
        selector = tmp / "clips.json"
        if a.highlights:
            selection = json.loads(a.highlights.read_bytes())
        else:
            selection = points(seat, items)
        with selector.open("x") as f:
            json.dump(selection, f)
        changed = "starting checker" if seat == "defender" else "starting carrier"
        title = a.title or ("Take it back" if seat == "defender" else "Beat the check")
        note = (
            f"Recorded three-second Puck + CTU practices. Only the {changed} changes. "
            "Both skaters react. Goalie inputs are held. "
            "Only starts that agree through the first different choice are available here. "
        )
        note += (
            "Handpicked examples."
            if a.highlights
            else "Largest gain and largest loss by control margin."
        )
        film.assemble(
            argparse.Namespace(
                dest=a.dest,
                sets=paths,
                labels=a.labels,
                partial=True,
                highlights=selector,
                reel=not a.all,
                pair=[[0, 1, "Practice"]],
                view=a.view,
                title=title,
                intro=a.intro,
                note=note,
            )
        )


def show(a):
    seat, items = cases(a.folder, a.arm, a.partial)
    for c in items:
        row = c["rows"][1]
        pair = [x[seat] for x in c["rows"]]
        details = [
            tuple(u[k] for u in pair)
            for k in ("control", "attackingTime", "strip", "lastResort", "escape", "moves", "gf", "ga")
        ]
        print(
            c["key"],
            "OK" if c["paired"] else "DRIFT",
            c["move"],
            round(c["first"] / 30, 2),
            *details,
            row.get("choices", {}),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--arm", type=int, default=1)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--dest", type=Path)
    p.add_argument("--view", choices=("hands", "eyes", "ice", "height"), default="hands")
    p.add_argument("--title")
    p.add_argument(
        "--intro", default="Compare the same opening. The player on the right learned both roles."
    )
    p.add_argument("--labels", nargs=2, default=["Switch", "Sparring"])
    p.add_argument("--all", action="store_true")
    p.add_argument("--highlights", type=Path)
    a = p.parse_args()
    if a.dest:
        build(a)
    else:
        show(a)
