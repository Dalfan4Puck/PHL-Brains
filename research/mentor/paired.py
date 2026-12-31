"""Contrast complete seats, clustering both colours and all openings of a source game."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import json
import numpy as np
from zipfile import ZipFile

FIELDS = ("heldFromHitShift", "combined", "moving")
SCALE = np.asarray([1, 1, 0.01])


def paired(a, b):
    if not a or set(a) != set(b):
        raise ValueError("Need the same nonempty list of paired shifts")
    games = defaultdict(list)
    change = np.zeros((2, 2), int)
    for k in sorted(a):
        name, side = k.split(":")
        if side not in ("red", "blue") or name + ":" + ("blue" if side == "red" else "red") not in a:
            raise ValueError("Missing other side")
        change[a[k][FIELDS[0]], b[k][FIELDS[0]]] += 1
        games[name.split("-")[1]].append([b[k][m] - a[k][m] for m in FIELDS])
    diff = np.asarray([np.sum(v, 0) for v in games.values()])
    n = len(diff)
    total = diff.sum(0)
    # Descriptive intervals for total change on a same-size set of games.
    # Each resampled game includes its two colours and every included start.
    resample = np.random.default_rng(5241).integers(n, size=(10000, n))
    lo, hi = np.percentile(diff[resample].sum(1), [2.5, 97.5], axis=0)

    def units(x):
        return [int(x[0]), int(x[1]), round(x[2] * 0.01, 2)]

    return {
        "firstHoldMatrix": change.tolist(),
        "delta": units(total),
        "gamesUp": (diff > 0).sum(0).tolist(),
        "gamesDown": (diff < 0).sum(0).tolist(),
        "omitMin": units(total - diff.max(0)),
        "omitMax": units(total - diff.min(0)),
        "resampledLow": np.round(lo * SCALE, 2).tolist(),
        "resampledHigh": np.round(hi * SCALE, 2).tolist(),
        "byGame": {k: units(v) for k, v in zip(games, diff, strict=True)},
    }


def report(data, group):
    entries = data[group]
    return {
        a + " to " + b: paired(entries[a]["bySeat"], entries[b]["bySeat"])
        for a, b in combinations(entries, 2)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--group", default="replication")
    args = p.parse_args()
    if args.packet.is_dir():
        source = (args.packet / "counts.json").read_bytes()
    else:
        with ZipFile(args.packet) as f:
            source = f.read("counts.json")
    print(json.dumps(report(json.loads(source), args.group), indent=2))
