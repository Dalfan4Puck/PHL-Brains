"""Separate the roles of recorded wrist and skating commands in the deflection probe."""

from pathlib import Path
import numpy as np
from collections import Counter
import argparse
from research.flight.local import open_ice
from .deflect import FIELDS, offers, trial, verify, measure


def plan(own, other, keys):
    u = own["commands"].copy()
    if len(u) != 60 or len(other["commands"]) != 60:
        raise ValueError("Need full live trials")
    which = slice(0, 5) if keys else slice(5, 8)
    u[:, 0, which] = other["commands"][:, 0, which]
    return u


def simulate(args):
    if not 0 <= args.shard < args.parts:
        raise ValueError("Invalid worker")
    if args.dest.resolve() == args.recordings.resolve():
        raise ValueError("Use a separate destination")
    for j, (name, b, p) in enumerate(offers(args.offers)):
        if j % args.parts != args.shard:
            continue
        sources = read(args.recordings / name)
        verify(sources)
        out = args.dest / name
        out.mkdir(parents=True, exist_ok=True)
        for keys in (False, True):
            for side, direction in enumerate(("left", "right")):
                w = ("feet-" if keys else "wrist-") + direction
                path = out / (w + ".npz")
                if path.exists():
                    continue
                u = plan(sources[side], sources[1 - side], keys)
                with open_ice(out / (w + "-" + str(len(list(out.glob(w + "-*")))))) as ice:
                    tape = trial(ice, b, p, -2.0 if not side else 2.0, copy=u)
                check(tape, sources[side], u)
                with path.open("xb") as f:
                    np.savez_compressed(f, **tape)
                print(name, w, measure(tape), flush=True)


def check(row, own, commands):
    from phl_brains.ctu.protocol import timing

    if not all(np.array_equal(own[k][0], row[k][0]) for k in FIELDS):
        raise ValueError("Different start")
    if not np.array_equal(commands, row["commands"]):
        raise ValueError("Action mismatch")
    first = np.flatnonzero((own["commands"] != commands).any((1, 2)))
    t = sum(timing(k) for k in range(int(first[0]))) if len(first) else len(row["ticks"])
    if not np.array_equal(row["ticks"][:t], own["ticks"][:t]):
        raise ValueError("Pre-action drift")


def read(d, labels=("left", "right", "swap-left", "swap-right")):
    rows = []
    for label in labels:
        with np.load(d / (label + ".npz"), allow_pickle=False) as q:
            rows.append(dict(q))
    return rows


def recount(root, dest):
    records = {}
    out = [Counter() for _ in range(4)]
    for path in sorted(root.glob("G*-*-*")):
        original = read(path)
        verify(original)
        swaps = read(dest / path.name, ["wrist-left", "wrist-right", "feet-left", "feet-right"])
        rows = []
        for side in (0, 1):
            own = original[side]
            for keys in (False, True):
                check(swaps[2 * int(keys) + side], own, plan(own, original[1 - side], keys))
            x = [measure(d) for d in (own, swaps[side], swaps[side + 2], original[side + 2])]
            for label, result in enumerate(x):
                out[label].update(result)
            rows.append(x)
        records[path.name] = rows
    if len(records) != 24:
        raise ValueError("Missing starts")
    print("Correct, exchanged wrist, exchanged skating, exchanged both")
    for a in out:
        print(dict(a))
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--offers", type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if a.offers:
        simulate(a)
    else:
        recount(a.recordings, a.dest)
