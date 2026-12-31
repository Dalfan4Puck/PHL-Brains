"""Freeze the second look from Uriel, Calibrated Ghosts, on additional defenders.

https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8258503663
Inputs are visible to one skater. The event selection is retrospective.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from . import lead

EXCLUDE = ("G081", "G100")
SAMPLES = (12, 15)


def summarize(rows):
    output = {}

    def count(r):
        return [sum(x["returned"] for x in r), len(r)]

    for delay in SAMPLES:
        for confident in [False, True]:
            group = [
                row for row in rows if row["delay"] == delay and (not confident or row["own"] > 0.5)
            ]
            output[str(delay) + ("+" if confident else "")] = dict(
                closing=count([x for x in group if x["delta"] < 0]),
                other=count([x for x in group if x["delta"] >= 0]),
                games=len({x["game"] for x in group}),
            )
    return output


def examine(views, hit, defender, reader, game, key):
    d = hit["first"]
    early = hit["defender"]["lead"]
    if not hit["beaten"] or early[1] <= early[0] or game in EXCLUDE:
        return
    clock = lead.timebase(len(views))
    own, rival = lead.distances(views[:, defender].astype("f8"))
    for delay in SAMPLES:
        j = d + delay
        elapsed = int(clock[j]) - hit["hit"]
        back = hit["returned"]
        # The tick at clock[j] has not been observed when the order is sent.
        if back is not None and back < elapsed:
            continue
        yield dict(
            key=key,
            game=game,
            hit=hit["hit"],
            delay=delay,
            elapsed=elapsed,
            height=float(views[j, defender, 26]),
            gap=float(rival[j]),
            delta=float(rival[j] - rival[j - 3]),
            selfGap=float(own[j]),
            own=float(reader[j, 1]),
            returned=not hit["denial"],
            back=back,
        )


def next_owner(record, row):
    """After the current defensive run ends, identify the next owner before one second."""
    mark = record["hit"]
    through = mark + record["elapsed"] - 1
    deadline = mark + 100
    if not mark <= through < deadline <= row["ticks"]:
        raise ValueError("Short shift")
    mine = row["events"]["defender"]["control"]
    rival = row["events"]["carrier"]["control"]
    if any(lo <= through < hi for lo, hi in rival):
        raise ValueError("Already returned")
    release = next((end for t, end in mine if t <= through < end), None)
    if release is not None and release >= deadline:
        return "held", True
    after = release if release is not None else through + 1
    first = min((t for t, e in mine if after <= t < deadline), default=deadline)
    second = min((t for t, e in rival if after <= t < deadline), default=deadline)
    choice = "loose" if first == second == deadline else "defender" if first < second else "carrier"
    return choice, release is not None


def outcomes(rows):
    values = {}
    for delay in SAMPLES:
        current = [x for x in rows if x["delay"] == delay and x["delta"] < 0]
        for level in [True, False]:
            group = [x for x in current if (x["height"] > 0.22) == level]
            fields = {
                k: sum(x["next"] == k for x in group) for k in ("defender", "carrier", "loose", "held")
            }
            fields["lostAndStayedLoose"] = sum(x["next"] == "loose" and x["owns"] for x in group)
            fields["n"] = len(group)
            fields["median"] = float(np.median([x["gap"] for x in group])) if group else None
            values[str(delay) + ("high" if level else "low")] = fields
    return values


def check(root, reports, name):
    play = json.loads((reports / (name + "All.json")).read_bytes())["byStart"]
    rows = []
    for key, row in play.items():
        folder = root / name / key
        s = 1 - int(row["meta"]["carrier"]) // 5
        game = row["meta"]["opening"].split("-")[1]
        hits = list(lead.data(folder, row))
        if not hits:
            continue
        with np.load(folder / "views.npz", allow_pickle=False) as f:
            views, read = f["obs"], f["read_" + str(s)]
        for hit in hits:
            for record in examine(views, hit, s, read, game, key):
                record["next"], record["owns"] = next_owner(record, row)
                rows.append(record)
    return rows


def run(a):
    raw = {}
    for name in a.sets:
        raw[name] = check(a.raw, a.reports, name)
        counts = summarize(raw[name])
        print(name, [(z["closing"], z["other"]) for z in counts.values()], flush=True)
    total = summarize([x for rows in raw.values() for x in rows])
    print("all", total)
    complete = outcomes([x for rows in raw.values() for x in rows])
    print("closing", complete)
    with a.out.open("x") as f:
        json.dump(dict(counts=total, series=raw, closing=complete), f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "reports", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("sets", nargs="+")
    run(p.parse_args())
