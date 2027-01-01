"""Recount stick reversals in a 1v1. Keep the off-puck and contested cases separate."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
from phl_brains.ctu import score
from phl_brains.ctu.protocol import timing

from . import crossover, lineplay, recount, compare


def scan(commands, distance, at, owner, pulse, slot, applied=None):
    """Assign each reversal to the decision that would complete it."""
    n = len(commands)
    if (
        commands.shape != (n, 3)
        or distance.shape != (n,)
        or at.shape != (n,)
        or owner.shape != pulse.shape
    ):
        raise ValueError("Unmatched wrist commands")
    if slot not in (0, 5) or n < 1 or at[0] != 0 or at[-1] >= len(pulse) or (np.diff(at) <= 0).any():
        raise ValueError("Invalid seat or clock")
    w = np.diff(commands, axis=0)
    reverse = w[1:] * w[:-1] < 0
    large = reverse[:, 1:] & (np.minimum(abs(w[1:, 1:]), abs(w[:-1, 1:])) > 3)
    flick = np.zeros(n, bool)
    roll = np.zeros(n, bool)
    flick[2:] = large.any(1)
    roll[2:] = reverse[:, 0]
    prior = np.r_[-1, owner[at[1:] - 1]]
    count = np.r_[0, pulse.astype(int).cumsum()]
    full = at + 30 <= len(owner)
    touched = count[np.minimum(at + 30, len(owner))] > count[at]
    if applied is None:
        applied = np.zeros(n, bool)
    if applied.shape != (n,) or applied.dtype != np.bool_:
        raise ValueError("Missing interventions")

    def counters(mask):
        def total(x):
            return int((mask & x).sum())

        return dict(
            n=int(mask.sum()),
            pitchOrYaw=total(flick),
            followedByAnother=total(flick & np.r_[flick[1:], False]),
            rollReverse=total(roll),
            scroll=total(np.r_[False, w[:, 0] != 0]),
            slowed=total(applied),
            slowedNearTouch=total(applied & touched & full),
            cutShort=total(flick & ~full),
            noTouch=total(flick & ~touched & full),
            soon=total(flick & touched & full),
        )

    return dict(
        all=counters(np.ones(n, bool)),
        far=counters(distance > 4),
        near=counters(distance <= 4),
        own=counters(prior == slot),
        rival=counters(prior == 5 - slot),
        loose=counters(prior < 0),
    )


def leg(path, row, changed, side):
    slot = row["meta"]["carrier"] ^ (5 * int(side == "defender"))
    seat = slot // 5
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        frames = [SimpleNamespace(b=b, f=p) for b, p in zip(f["b"], f["f"], strict=True)]
        raw, orders = f["ticks"], f["commands"][:, slot, 5:8]
    b, h = score.samples(frames, raw)
    owner = score.custody(raw[:, 4:10], b, h)
    contact = (h[:, slot, 0] > 0.5) & (h[:, slot, 1] > 0.003)
    at = np.cumsum([0] + [timing(i) for i in range(len(orders) - 1)])
    with np.load(path / "views.npz", allow_pickle=False) as f:
        distance = f["obs"][:, seat, 17]
        applied = None
        carried = np.zeros(len(orders), bool)
        if changed:
            read = f[f"read_{seat}"]
            if (
                read.shape not in ((len(orders), 114), (len(orders), 118))
                or not np.isin(read[:, 113], [0, 1]).all()
            ):
                raise ValueError("Wrong reach estimate")
            if read.shape[1] == 118:
                carried = read[:, 114] > 0
                if (
                    not np.isin(read[:, 114], [0, 1]).all()
                    or (carried & ((read[:, 111] >= 0.025) | (read[:, 112] >= 0.15))).any()
                ):
                    raise ValueError("Approach encroached on contact")
            applied = read[:, 113] > 0
            if not np.array_equal(
                applied, (read[:, 110] > 0) & (read[:, 111] < 0.025) & (read[:, 112] < 0.15)
            ):
                raise ValueError("Unmatched actuator")
    result = scan(orders, distance, at, owner, contact, slot, applied)
    result["all"]["humanApproach"] = int(carried.sum())
    if result["all"]["pitchOrYaw"] != row[side]["flicks"]:
        raise ValueError("Different reversal count")
    return result


def reduce(rows):
    if not rows:
        raise ValueError("No observations")
    return {k: {f: sum(x[k][f] for x in rows) for f in v} for k, v in rows[0].items()}


def cleared(card):
    old, new = card["before"], card["after"]
    return bool(
        2 * new["flicks"] <= old["flicks"]
        and new["strip"] >= old["strip"]
        and new["lastResort"] >= old["lastResort"]
        and new["ga"] <= old["ga"]
        and new["margin"] >= old["margin"]
    )


def report(source, folder, matchup="quiet"):
    def load(tag):
        rows = json.loads((folder / (tag + "All.json")).read_bytes())["byStart"]
        recount.check_set(rows, tag)
        return rows

    if matchup not in ("quiet", "approachgrip", "pickupstance"):
        raise ValueError("Need a defending grip test")
    [(left, right)] = [(one, two) for label, one, two in recount.PAIRS if label == matchup]
    a, b = load(left), load(right)
    keys, _ = compare.pairs(a, b)
    flags = crossover.read_flags(folder, matchup, a)
    main = lineplay.compare_roles([(a, b, "defender")])
    keep = [k for k in keys if k not in flags]
    matched = lineplay.compare_roles([({k: a[k] for k in keep}, {k: b[k] for k in keep}, "defender")])
    measures = {}
    for tag, rows, change in ((left, a, left != "exchangeA"), (right, b, True)):
        by_key = {k: leg(source / tag / k, rows[k], change, "defender") for k in keys}
        measures[tag] = dict(
            total=reduce(list(by_key.values())),
            matched=reduce([by_key[k] for k in keep]),
            acted=sum(x["all"]["slowed"] > 0 for x in by_key.values()),
        )
        print(tag, measures[tag]["total"]["all"], flush=True)
    return dict(
        eligible=cleared(main) if matchup == "quiet" else None,
        early=sorted(flags),
        all=main,
        stable=matched,
        arm=measures,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--matchup", choices=["quiet", "pickupstance", "approachgrip"], default="quiet")
    a = p.parse_args()
    study = report(a.source, a.folder, a.matchup)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(study, f, allow_nan=False, indent=2)
