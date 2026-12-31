"""Audit the next touch after every controlled disruption, including misses."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from phl_brains.ctu import score, geometry as g
from . import recount, review


def why(t, slot, owner, puck, bodies, touches):
    if t >= len(puck):
        return "ended"
    if owner[t] == slot:
        raise ValueError("Not a loss")
    pulse = (touches[:, :, 0] > 0.0) & (touches[:, :, 1] > 0.003)
    block = (touches[:, :, 6:8] > 0.0).any((1, 2))
    last = np.flatnonzero((block | pulse.any(1))[: t + 1])
    if not len(last):
        return "none"
    z = last[-1]
    i = bodies[t, slot]
    # A diagnostic partition in the same order as the custody test.
    if block[z]:
        return "blocked"
    if t - z > 30:
        return "expired"
    if pulse[z].sum() > 1:
        return "simultaneous"
    if pulse[z, 5 - slot]:
        return "countercheck"
    if not pulse[z, slot]:
        return "goalie"
    if g.length(g.blade(i)[0] - puck[t, :3]) >= 0.88:
        return "gap"
    if g.length(g.flat(i[11:14] - puck[t, 3:6])) >= 8.0:
        return "slip"
    if i[3] >= 0.5:
        return "fall"
    if puck[t, 1] >= 0.5:
        return "height"
    raise ValueError("Unexplained loss")


def audit(path, record):
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        raw = f["ticks"]
        frames = [SimpleNamespace(b=u, f=v) for u, v in zip(f["b"], f["f"], strict=True)]
    b, h = score.samples(frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    rows = []
    for role, seat in (
        ("carrier", record["meta"]["carrier"]),
        ("defender", 5 - record["meta"]["carrier"]),
    ):
        for hit in record["events"][role]["hits"]:
            i = hit["tick"]
            end = min(i + 130, len(owner))
            rel = owner[i:end]
            first = np.flatnonzero(rel >= 0)
            next_side = "neither" if not len(first) else "us" if rel[first[0]] == seat else "them"
            holds = review.bursts(rel == seat)
            r = dict(
                role=role,
                seat=seat,
                start=path.name,
                tick=i,
                beaten=hit["beaten"],
                first=next_side,
                clean=hit["held"],
                separate=hit["separated"],
                simultaneous=hit["simultaneous"],
                best=max([int(z - a) for a, z in holds] or [0]),
                seconds=int((rel == seat).sum()) / 100.0,
            )
            if next_side == "us":
                a, z = map(int, holds[0])
                t = i + z
                reason = why(t, seat, owner, puck, b, h) if t < end else "censored"
                r.update(
                    wait=int(a),
                    run=int(z - a),
                    loss=reason,
                    speed=float(g.length(g.flat(b[i + a, seat, 11:14]))),
                    separation=float(g.length(g.blade(b[i + a, 5 - seat])[0] - puck[i + a, :3])),
                )
            rows.append(r)
    return rows


def report(rows):
    results = {}
    for role in ("defender", "carrier"):
        events = [r for r in rows if r["role"] == role]
        first = [r for r in events if r["first"] == "us"]
        lost = [r for r in first if not r["clean"]]
        item = dict(
            interruptions=len(events),
            first=Counter(r["first"] for r in events),
            clean=sum(r["clean"] for r in events),
            earlyLoss=Counter(r["loss"] for r in lost),
            firstToHalf=sum(r["run"] >= 50 for r in first),
            anyToQuarter=sum(r["best"] >= 25 for r in first),
            immediate=sum(r["wait"] == 0 for r in first),
        )
        if lost:
            item.update(
                failedMedian=int(np.median([r["run"] for r in lost])),
                failedUnderTen=sum(r["run"] < 10 for r in lost),
            )
        print(role, item)
        results[role] = item
    return dict(summary=results, events=rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("matches", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("tag", choices=list(recount.PLAYERS))
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    book = json.loads((args.records / (args.tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, args.tag)
    shifts = []
    for key, row in book.items():
        if any(x["hits"] for x in row["events"].values()):
            shifts.extend(audit(args.matches / args.tag / key, row))
    with args.dest.open("x", encoding="utf8") as file:
        json.dump(report(shifts), file, indent=2, allow_nan=False)
