"""Split a check at the former carrier's first return. All clocks use native ticks."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

COLUMNS = (
    "checkTick endExclusive firstCheckerTick firstReturnTick firstReclaimTick "
    "windowTicks beforeReturn afterReturn checkerTicks rivalTicks looseTicks "
    "checkerRest rivalRest checkerAll rivalAll"
).split()


def first(possession, start, slot):
    at = np.flatnonzero(possession[start:] == slot)
    return int(at[0] + start) if len(at) else -1


def trace(owner, t, checker):
    """Report missing control within the available film as -1, even in short shifts."""
    end = len(owner)
    if not 0 <= t < end or checker not in (0, 5):
        raise ValueError("Invalid source or event")
    rival = 5 - checker
    stop = min(end, t + 100)
    take = first(owner, t, checker)
    back = first(owner, t, rival)
    reclaim = first(owner, back + 1, checker) if back >= 0 else -1
    cut = stop if back < 0 else min(stop, back)
    us, them = owner == checker, owner == rival
    before = int(us[t:cut].sum())
    after = int(us[cut:stop].sum())
    enemy = int(them[t:stop].sum())
    return dict(
        zip(
            COLUMNS,
            (
                t,
                end,
                take,
                back,
                reclaim,
                stop - t,
                before,
                after,
                before + after,
                enemy,
                stop - t - before - after - enemy,
                int(us[t:].sum()),
                int(them[t:].sum()),
                int(us.sum()),
                int(them.sum()),
            ),
            strict=True,
        )
    )


def note(owner, tick, mark=-1, checker=-1):
    # Trial metadata only. Neither choice scoring nor the observations read these.
    if len(owner) > 360 or not 0 <= tick < len(owner):
        raise ValueError("Wrong practice clock")
    data = np.full(365, -2, "i2")
    back = first(owner, mark, 5 - checker) if mark >= 0 else -1
    data[:5] = [tick, len(owner), mark, checker, back]
    data[5 : len(owner) + 5] = owner
    return data


def clocks(record):
    owner = np.full(record["ticks"], -1, "i1")
    for i, role in enumerate(("carrier", "defender")):
        for a, b in record["events"][role]["control"]:
            if not 0 <= a < b <= len(owner) or np.any(owner[a:b] != -1):
                raise ValueError("Conflicting control spans")
            owner[a:b] = 5 * i
        if (owner == 5 * i).sum() != record[role]["control"]:
            raise ValueError("Wrong control total")
    return owner


def rows(source, players):
    for tag in players:
        records = json.loads((source / (tag + "All.json")).read_bytes())["byStart"]
        for key, play in sorted(records.items()):
            owner = clocks(play)
            for n, role in enumerate(("carrier", "defender")):
                for hit in play["events"][role]["hits"]:
                    yield dict(
                        player=tag,
                        start=key,
                        checker=role,
                        beaten=int(hit["beaten"]),
                        clean=int(hit["held"]),
                        **trace(owner, hit["tick"], 5 * n),
                    )


def write(source, players, dest):
    lines = list(rows(source, players))
    if not lines:
        raise ValueError("No matched play data")
    with dest.open("x", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(lines)
    print(len(lines), "direct checks across", len(players), "player pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("players", nargs="+")
    a = p.parse_args()
    write(a.source, a.players, a.dest)
