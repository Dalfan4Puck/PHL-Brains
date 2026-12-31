"""Describe the first chance to chase in a carry from the recorded physical traces."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from phl_brains.ctu import score, geometry as g
from . import review, secondlook


def episodes(attack, chance, horizon=40):
    for a, b in review.bursts(attack):
        k = np.flatnonzero(chance[a + 7 : b])
        if len(k):
            t = int(a + 7 + k[0])
            yield t, int(b), min(int(b), t + horizon, len(attack) - 1)


def result(t, b, u, attack, own, gap, plane, dz, body, pulse, events):
    k = t + int(np.argmin(plane[t : u + 1]))
    hit = events.get(b) if b == u else None
    if hit is not None and not pulse[b]:
        raise ValueError("A reported check needs a touch")
    acted = bool(pulse[t + 1 : u + 1].any())
    distance = float(body[t : u + 1].min())
    radius = float(plane[k])
    kind = (
        "checked"
        if hit
        else "touch"
        if acted
        else "far"
        if radius > 0.55
        else "high"
        if dz[k] > 0.25
        else "close"
    )
    returned = bool(hit and attack[b : b + 100].any())
    after = t + 100
    status = (
        "short"
        if after >= len(own)
        else "rival"
        if attack[after]
        else "ours"
        if own[after]
        else "unclaimed"
    )
    return dict(
        at=t,
        until=u,
        hit=b if hit else None,
        kind=kind,
        status=status,
        early=u - t < 40 and b > u,
        held=bool(hit and hit["held"]),
        separated=bool(hit and hit["separated"] and not hit["held"]),
        returned=returned,
        complete=bool(hit and b + 100 <= len(own)),
        distance=distance,
        initial=float(body[t]),
        blade=float(gap[t : u + 1].min()),
        offset=radius,
        atNearest=k,
        height=float(dz[k]),
        initialBlade=float(gap[t]),
    )


def chances(b, h, puck, owner, i, hits):
    j = 5 - i
    body = g.flat(b[:, i, 4:7])
    hand = g.blade(b[:, i])[0]
    rival = g.flat(b[:, j, 4:7])
    velocity = g.flat(b[:, j, 11:14])
    disk = g.flat(puck[:, :3])
    direction = g.unit(np.array([0, (1 if i else -1) * g.NET]) - rival)
    beaten = ((rival - body) * direction).sum(-1) > 0.65
    rush = (velocity * direction).sum(-1) > 2.7
    d = g.length(body - disk)
    pulse = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    gap = g.length(hand - puck[:, :3])
    plane = g.length(g.flat(hand) - disk)
    dz = hand[:, 1] - puck[:, 1]
    chance = (b[:, i, 3] < 0.5) & beaten & rush & (d < 4.2) & (puck[:, 1] < 0.24)
    events = {s["tick"]: s for s in hits}
    own = owner == i
    attack = owner == j
    return [
        result(t, v, u, attack, own, gap, plane, dz, d, pulse, events)
        for t, v, u in episodes(attack, chance)
    ]


def read(folder, row):
    with np.load(folder / "tape.npz", allow_pickle=False) as data:
        ticks = data["ticks"]
        b, h = score.samples(
            [SimpleNamespace(b=x, f=y) for x, y in zip(data["b"], data["f"], strict=True)], ticks
        )
    if json.loads((folder / "duel.json").read_bytes()) != row["meta"] or row["ticks"] != len(ticks):
        raise ValueError("Wrong shift")
    puck = ticks[:, 4:10]
    owner = score.custody(puck, b, h)
    c = row["meta"]["carrier"]
    out = {}
    for seat, i in (("defender", 5 - c), ("carrier", c)):
        if (owner == i).sum() != row[seat]["control"] or (owner == 5 - i).sum() != row[seat][
            "attackingTime"
        ]:
            raise ValueError("Control changed")
        out[seat] = chances(b, h, puck, owner, i, row["events"][seat]["hits"])
    return out


def summarize(rows):
    n = len(rows)
    return dict(
        opportunities=n,
        groups=Counter(v["kind"] for v in rows),
        end=Counter(v["status"] for v in rows),
        stats={
            k: sum(v[k] for v in rows) for k in ("early", "held", "separated", "complete", "returned")
        },
        median={
            k: float(np.median([v[k] for v in rows])) if n else None
            for k in ("distance", "initial", "blade", "initialBlade")
        },
        near=sum(v["distance"] < 2.7 for v in rows),
        stillWide=sum(v["distance"] >= 2.7 and v["kind"] == "far" for v in rows),
    )


def report(root, checks, tag):
    table = secondlook.table(checks, tag)
    shifts = {k: read(root / tag / k, row) for k, row in table.items()}
    info = {}
    for role in ("defender", "carrier"):
        group = [d[role] for d in shifts.values()]
        summary = summarize([x for v in group for x in v])
        summary["shifts"] = len(group)
        summary["chases"] = sum(bool(x) for x in group)
        summary["goals"] = [sum(x[role][k] for x in table.values()) for k in ("gf", "ga")]
        info[role] = summary
        print(tag, role, summary, flush=True)
    return dict(summary=info, shifts=shifts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "checks", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("groups", nargs="+")
    a = p.parse_args()
    results = {k: report(a.root, a.checks, k) for k in a.groups}
    with a.out.open("x") as f:
        json.dump(results, f, allow_nan=False)
