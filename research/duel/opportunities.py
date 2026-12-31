"""Count opportunities for the earlier and later turns from the exact observations."""

import argparse
import json
from pathlib import Path
import numpy as np
from phl_brains.ctu.protocol import timing
from . import escape, peel, transition


def openings(view, readings, start, available):
    if view.shape != (len(readings), 152) or not np.isfinite(view).all():
        raise ValueError("Expected this skater's recorded observations")
    now = np.cumsum([0] + [timing(j) for j in range(len(view))])
    if now[-1] != start + available or start < 0 or available < 50:
        raise ValueError("Short or shifted observation record")
    soon = (now[:-1] > start) & (now[:-1] <= start + 50)
    active = np.flatnonzero(soon & (np.arange(len(view)) >= 3))

    def count(test):
        return int(sum(bool(test(view[i : i + 1], readings[i : i + 1])) for i in active))

    return dict(
        samples=len(active),
        belief=int((readings[active, 1] > 0.57).sum()),
        bodiesClose=int((view[active, 82] <= 2.35).sum()),
        early=count(escape.pressure),
        near=count(peel.eligible),
    )


def opportunities(root, record, index, subset):
    role = record["role"]
    tag = record["series"][index]
    totals = []
    for key, row in record["details"][index].items():
        if subset and key not in record["matched"]:
            continue
        path = root / tag / key
        data = json.loads((path / "duel.json").read_bytes())
        side = int(data["carrier"] != 5 * transition.ROLES.index(role))
        with np.load(path / "views.npz", allow_pickle=False) as f:
            totals.append(
                openings(f["obs"][:, side], f["read_" + str(side)], row["start"], row["available"])
            )
    return totals


def summary(values):
    return dict(
        wins=len(values),
        early=sum(v["early"] > 0 for v in values),
        near=sum(v["near"] > 0 for v in values),
        both=sum(min(v["early"], v["near"]) > 0 for v in values),
        seen=sum(v["belief"] > 0 for v in values),
        close=sum(v["bodiesClose"] == v["samples"] and v["samples"] > 0 for v in values),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("transitions", type=Path)
    args = p.parse_args()
    doc = json.loads(args.transitions.read_bytes())
    for i, tag in enumerate(doc["series"]):
        for matched in (False, True):
            print(
                tag, "same" if matched else "all", summary(opportunities(args.source, doc, i, matched))
            )
