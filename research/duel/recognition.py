"""What did the player think just before a stick check? After-play diagnostic only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import mind, observer, readback, recount, replyclock


def exposure(o):
    """The two geometry tests for a contested strike, without choosing sides."""
    _, tip, _ = mind.relative(o)
    common = (o[..., 9] < 0.5) & (o[..., 17] < 3.4) & (o[..., 18] < 0.38) & (o[..., 82] < 5)
    attack = common & (o[..., 29] < 1.1) & (np.linalg.norm(tip - o[..., 15:17], axis=-1) < 2.1)
    return attack, common & (o[..., 29] < 1.6)


def selected(y, role):
    if role not in (1, 2):
        raise ValueError("Expected an on-puck or off-puck read")
    # As in strikepath.role, ties go to the challenger.
    return (y[..., role] >= 0.48) & ((y[..., 1] > y[..., 2]) == (role == 1))


def lead(starts, t, run, distance):
    """Use the last decision at least 'distance' ticks before loss.

    A read at t still has the outcome from t-1. The selected sample has
    to be within this uninterrupted hold. Never move a late read earlier.
    """
    j = int(np.searchsorted(starts, t - distance, side="right")) - 1
    if j <= 0 or starts[j] <= t - run:
        return None
    return j


def summarize(y, old, new, opportunity, side):
    def count(m):
        return int(np.count_nonzero(m))

    a, b = [selected(v, side) for v in (old, new)]
    good = opportunity & (y == side)
    bad = opportunity & (y != side)
    return dict(
        eligible=count(opportunity),
        held=count(good),
        oldRight=count(good & a),
        newRight=count(good & b),
        oldLoose=count(good & (old.argmax(-1) == 0)),
        newLoose=count(good & (new.argmax(-1) == 0)),
        fixed=count(good & b & ~a),
        lost=count(good & a & ~b),
        oldFalse=count(bad & a),
        newFalse=count(bad & b),
        falseWhileRival=[count(bad & (y == 3 - side) & x) for x in (a, b)],
    )


def check(book, seat, arrays, role):
    o, y, valid, old, new = arrays[:5]
    can = exposure(o)[role - 1] & valid
    other = "defender" if seat == "carrier" else "carrier"
    result = dict(all=summarize(y, old, new, can, role))
    records = tuple(book.values())
    if len(records) != len(o):
        raise ValueError("One sequence per shift")
    timeline = [replyclock.clock(int(used.sum()))[:-1] for used in valid]
    for dt in (15, 8, 4, 0):
        tries = np.zeros_like(valid)
        taken = np.zeros_like(valid)
        total = 0
        for i, r in enumerate(records):
            for hit in r["events"][other if role == 1 else seat]["hits"]:
                total += 1
                j = lead(timeline[i], hit["tick"], hit["run"], dt)
                if j is None:
                    continue
                if y[i, j] != role or tries[i, j]:
                    raise ValueError("Inconsistent encounter")
                tries[i, j] = True
                taken[i, j] = hit["held"]
        result[str(dt)] = dict(
            events=total,
            available=int(tries.sum()),
            all=summarize(y, old, new, can & tries, role),
            taken=summarize(y, old, new, can & taken, role),
        )
    return result


def study(root, records, tag, pack):
    book = json.loads((records / (tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, tag)
    out = {}
    for seat in ("carrier", "defender"):
        arrays = readback.predict(pack, readback.collect(root / tag, book, seat))
        for role, name in [(1, "protect"), (2, "dispossess")]:
            v = check(book, seat, arrays, role)
            out[seat + "-" + name] = v
            a = v["all"]
            print(
                tag,
                seat,
                name,
                *[a[k] for k in ("held", "oldRight", "newRight", "oldFalse", "newFalse")],
                *(tuple(v["8"]["all"][k] for k in ("held", "oldRight", "newRight")),),
                flush=True,
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reader", "root", "records", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(1)
    with np.load(a.reader, allow_pickle=False) as f:
        pack = observer.read(f, json.loads(f["eyeinfo"].tobytes()))
    result = {k: study(a.root, a.records, k, pack) for k in a.tags}
    with a.dest.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
