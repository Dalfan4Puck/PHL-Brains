"""Which skater understood the check on its very next decision? Offline diagnostic only."""

import argparse
import csv
from pathlib import Path
import json
import numpy as np

from phl_brains.ctu.protocol import timing
from . import recount, regains

STATES = ("loose", "checker", "carrier")
ROLES = ("carrier", "defender")


def read_pair(a, b, ticks):
    """Return both 30 Hz estimates in checker coordinates and the latest completed tick."""
    if not len(a) or len(a) != len(b) or a.ndim != 2 or b.ndim != 2 or min(a.shape[1], b.shape[1]) < 5:
        raise ValueError("Need two decision logs")
    for row in (a, b):
        estimate = row[:, :3]
        if not (
            (estimate >= 0).all()
            and np.allclose(estimate.sum(-1), 1)
            and np.isin(row[:, 4], (0, 1)).all()
        ):
            raise ValueError("Invalid belief or pressure flag")
    ends = np.cumsum([timing(i) for i in range(len(a))])
    if ends[-1] != ticks:
        raise ValueError("Incomplete shift")
    # Decision zero precedes physics. The final tick has no following request.
    return ends[:-1] - 1, a[1:, :3], b[1:, [0, 2, 1]], a[1:, 4], b[1:, 4]


def views(owner, index, hit, logs):
    """Sample a check without requiring a future half-second hold or an immediate gain."""
    latest, checker, carrier, press, reply = logs
    t = hit["tick"]
    if (
        index not in (0, 5)
        or t < 8
        or t + 15 > len(owner)
        or not (owner[t - 8 : t] == 5 - index).all()
        or (owner[t : t + 15] == 5 - index).any()
    ):
        raise ValueError("Expected a direct interruption")
    first = int(np.searchsorted(latest, t))
    if first == len(latest):
        raise ValueError("No decision after check")
    for step in (0, 3, 6, 12):
        i = first + step
        if i >= len(latest):
            break
        tick = int(latest[i])
        truth = {-1: 0, index: 1, 5 - index: 2}[owner[tick]]
        us = int(checker[i].argmax())
        them = int(carrier[i].argmax())
        yield dict(
            hit=t,
            held=int(hit["held"]),
            beaten=int(hit["beaten"]),
            step=step,
            tick=tick,
            delay=tick + 1 - t,
            truth=STATES[truth],
            checker=STATES[us],
            carrier=STATES[them],
            agree=int(us == them),
            bothRight=int(us == truth == them),
            checkerPress=int(press[i]),
            carrierPress=int(reply[i]),
            checkerConfidence=float(checker[i, us]),
            carrierConfidence=float(carrier[i, them]),
        )


def shift(path, record, role):
    if json.loads((path / "duel.json").read_bytes()) != record["meta"]:
        raise ValueError("Wrong player or start")
    hits = record["events"][role]["hits"]
    if not hits:
        return
    owner = regains.clocks(record)
    index = 5 * ROLES.index(role)
    seat = int(record["meta"]["carrier"] != index)
    with np.load(path / "views.npz", allow_pickle=False) as f:
        logs = read_pair(f["read_" + str(seat)], f["read_" + str(1 - seat)], len(owner))
    for hit in hits:
        yield from views(owner, index, hit, logs)


def scan(root, records, tag):
    if tag not in recount.EXCHANGE:
        raise ValueError("Expected an exchange schedule")
    book = json.loads((records / (tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, tag)
    for key, r in sorted(book.items()):
        for role in ROLES:
            for item in shift(root / tag / key, r, role):
                yield dict(player=tag, start=key, checkingRole=role, **item)


def count(rows):
    return [
        len(rows),
        sum(r["checker"] == r["truth"] for r in rows),
        sum(r["carrier"] == r["truth"] for r in rows),
        *(sum(r[k] for r in rows) for k in ("agree", "bothRight", "checkerPress", "carrierPress")),
    ]


def write(root, records, tags, dest):
    if not tags or len(set(tags)) != len(tags):
        raise ValueError("List each player pair once")
    lines = []
    print(
        "Pair checker delay state n correctChecking correctLosing agree bothCorrect pressChecking pressLosing"
    )
    for tag in tags:
        rows = list(scan(root, records, tag))
        for role in ROLES:
            for step in (0, 3):
                for state in STATES:
                    group = [
                        r
                        for r in rows
                        if r["checkingRole"] == role and r["step"] == step and r["truth"] == state
                    ]
                    if group:
                        print(tag, role, step, state, *count(group))
        lines.extend(rows)
    if not lines:
        raise ValueError("No checks")
    with dest.open("x", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "audits", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    write(a.source, a.audits, a.tags, a.dest)
