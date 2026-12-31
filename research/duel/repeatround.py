"""Compare two completed practice runs using repeatability of the common reference."""

import argparse
import base64
import gzip
import json
from pathlib import Path

from . import hunt, rounds


def schedule(meta):
    """Allow different candidates and number of workers only."""
    if meta["host"] != "cold" or meta["models"] < 2:
        raise ValueError("Need practice with fresh hosts")
    inputs = meta["inputs"]
    # Parent, rival, starting brain and wrist precede the candidates.
    return meta["seed"], meta["count"], meta["seat"], inputs[:4], inputs[3 + meta["models"] :]


def reference(path, key):
    tape = path.parent / "0" / (key + ".txt")
    return json.loads(gzip.decompress(base64.b64decode(tape.read_bytes(), validate=True)))


def same(a, b, ac, bc):
    """Check the track at millimetre resolution, both players' requests and control."""
    if a["source"] != b["source"] or a["key"] != b["key"]:
        raise ValueError("Different opening sources")
    x, y = a["rows"][0], b["rows"][0]
    if x["meta"] != y["meta"]:
        raise ValueError("Different opening parameters")
    return (
        x["initial"] == y["initial"]
        and x["outcome"] == y["outcome"]
        and all(ac[k] == bc[k] for k in ("lengths", "goal", "track"))
        and all(
            ac["rows"][s][f] == bc["rows"][s][f] for s in ("0", "1") for f in ("cmd", "hold", "hits")
        )
    )


def read(folder):
    meta = rounds.summary(folder)["meta"]
    items = {}
    for path in sorted(folder.glob("part-*/????-*/report.json")):
        data = json.loads(path.read_bytes())
        items[data["key"]] = (path, data)
    return meta, items


def compare(before, after, i, j):
    left, a = read(before)
    right, b = read(after)
    if schedule(left) != schedule(right) or a.keys() != b.keys():
        raise ValueError("Different schedules")
    if not (0 <= i < left["models"] and 1 <= j < right["models"]):
        raise ValueError("Invalid comparison arm")
    seat = left["seat"]
    plays, sources, far = {}, {}, {}
    drift, early = [], []
    for k, (p, u) in a.items():
        q, v = b[k]
        if not same(u, v, reference(p, k), reference(q, k)):
            drift.append(k)
        rows = [u["rows"][0], u["rows"][i], v["rows"][j]]
        if any(z["prefix"]["early"] for z in rows):
            early.append(k)
        plays[k] = rows
        sources[k] = u["source"]
        far[k] = [
            int(hunt.trace(path.parent, seat, index, row)[5])
            for (path, index), row in zip(((p, 0), (p, i), (q, j)), rows)
        ]

    def result(keys):
        if not keys:
            return None
        pairs = {k: plays[k][1:] for k in keys}
        sides = []
        for arm in range(3):
            stats = rounds.STATS + ["all_oursAtEnd", "late_sustained", "all_heldAtEnd"]
            entry = {s: sum(plays[k][arm][seat][s] for k in keys) for s in stats}
            entry["looseFar"] = sum(far[k][arm] for k in keys)
            entry["margin"] = sum(plays[k][arm]["outcome"] for k in keys)
            sides.append(entry)
        delta = {k: v[1]["outcome"] - v[0]["outcome"] for k, v in pairs.items()}
        return dict(
            n=len(keys),
            rows=sides,
            gain=sum(delta.values()),
            up=sum(d > 0 for d in delta.values()),
            down=sum(d < 0 for d in delta.values()),
            uncertainty=rounds.interval(pairs, sources, 1),
        )

    reject = set(drift + early)
    return dict(
        seat=seat,
        referenceDrift=drift,
        early=early,
        all=result(list(plays)),
        aligned=result([k for k in plays if k not in reject]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--left", type=int, required=True)
    p.add_argument("--right", type=int, required=True)
    args = p.parse_args()
    print(json.dumps(compare(args.before, args.after, args.left, args.right), allow_nan=False))
