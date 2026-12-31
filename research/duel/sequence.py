"""Give each 10 ms sample to the most recent check by this skater, and keep the original windows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import regains


def intervals(owner, ticks, checker):
    """One shift and one checking skater. Clip windows before the next check by that same skater."""
    ticks = list(ticks)
    if sorted(set(ticks)) != ticks or checker not in (0, 5):
        raise ValueError("Invalid checking order")
    counts = np.zeros(len(owner), "i2")
    for at in ticks:
        if not 0 <= at < len(owner):
            raise ValueError("Check outside shift")
        counts[at : at + 100] += 1
    credit = 0
    for n, t in enumerate(ticks):
        following = ticks[n + 1] if n + 1 < len(ticks) else -1
        window = regains.trace(owner, t, checker)
        stop = t + window["windowTicks"]
        end = min(following, stop) if following >= 0 else stop
        # Independently check the subtraction that can be performed on the public CSV.
        ours = int((owner[t:end] == checker).sum())
        rival = int((owner[t:end] == 5 - checker).sum())
        if end == stop:
            expected = window["checkerTicks"]
        else:
            expected = window["checkerRest"] - regains.trace(owner, following, checker)["checkerRest"]
        if ours != expected:
            raise ValueError("Missing ticks at an overlap")
        credit += ours
        after = window["firstReclaimTick"]
        back = window["firstReturnTick"]
        cut = min(end, back) if back >= 0 else end
        early = int((owner[t:cut] == checker).sum())
        # A gain after the rival's return need not be the checker's second spell.
        arrived = t <= after < stop
        yield dict(
            **window,
            nextCheck=following,
            creditEnd=end,
            uniqueChecker=ours,
            uniqueRival=rival,
            uniqueLoose=end - t - ours - rival,
            uniqueBefore=early,
            uniqueAfter=ours - early,
            postReturnGain=int(arrived),
            firstGainAfterReturn=int(arrived and window["firstCheckerTick"] == after),
            gainAfterNextCheck=int(arrived and after >= end),
        )
    if credit != int(((owner == checker) & (counts > 0)).sum()):
        raise ValueError("Did not count the union exactly once")


def common(left, right, tick, role):
    """Stop at the earlier next same-player check on either side of a matched pair."""
    side = {"carrier": 0, "defender": 5}[role]
    owners = []
    stop = tick + 100
    for record in left, right:
        owner = regains.clocks(record)
        checks = [h["tick"] for h in record["events"][role]["hits"]]
        if tick not in checks:
            raise ValueError("No matching check at this tick")
        stop = min(stop, len(owner), *(v for v in checks if v > tick))
        owners.append(owner)
    return stop, [int((o[tick:stop] == side).sum()) for o in owners]


def records(source, tags):
    if len(tags) != len(set(tags)):
        raise ValueError("Duplicate series")
    for name in tags:
        book = json.loads((source / (name + "All.json")).read_bytes())["byStart"]
        for key, row in sorted(book.items()):
            owner = regains.clocks(row)
            for seat, role in enumerate(("carrier", "defender")):
                hits = row["events"][role]["hits"]
                spans = intervals(owner, (x["tick"] for x in hits), 5 * seat)
                for hit, entry in zip(hits, spans, strict=True):
                    yield dict(
                        player=name,
                        start=key,
                        checker=role,
                        beaten=int(hit["beaten"]),
                        clean=int(hit["held"]),
                        **entry,
                    )


def write(source, players, dest):
    data = list(records(source, players))
    if not data:
        raise ValueError("No checks")
    with dest.open("x", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)
    print(
        len(data), "checks", sum(x["checkerTicks"] - x["uniqueChecker"] for x in data), "overlap ticks"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("players", nargs="+")
    a = p.parse_args()
    write(a.source, a.players, a.dest)
