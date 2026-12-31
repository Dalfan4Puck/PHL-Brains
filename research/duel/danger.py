"""Where did the defensive intervention happen and did the puck stay out?

A supplemental audit. Never changes a match score or the original clear
definition. Counts at the instant of the check use the last completed
physics sample of the carry, with no conditioning on the outcome.
"""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from phl_brains.ctu import geometry as g, score
from . import recount


def goal_threat(puck, owner, side):
    """Grade the actual puck, including when the defender holds it."""
    s = 1 if side == 0 else -1
    x = puck[:, 0] * s
    z = g.NET + puck[:, 2] * s
    vx = puck[:, 3] * s
    vz = puck[:, 5] * s
    mine = owner == side
    enemy = owner == 5 - side
    arriving = z / np.maximum(0.15, -vz)
    through = (
        (z >= 0) & (arriving < 0.56) & (vz < -0.85) & (abs(x + arriving * vx) < 1.6) & (puck[:, 1] < 1.5)
    )
    lane = (abs(x) < 2.1) & (z >= -0.12) & (z < 3.4)
    driving = lane & mine & (vz < -0.4)
    danger = (np.exp(-np.maximum(z, 0) * 0.22) / (1 + (x / 2.7) ** 4)) * (z > -0.1)
    danger = np.maximum(danger, through * 0.9)
    away = (abs(x) > 4) | (z >= 7) | (z < -0.75)
    return dict(
        attack=enemy,
        ours=mine,
        shot=through,
        low=lane,
        carried=driving,
        danger=danger,
        away=away,
        depth=z,
    )


def approach(owner, puck, b, h, side):
    """Count rival control spells. Gap uses the blade centre, not the collision mesh."""
    from .review import bursts

    blade = g.blade(b[:, side])[0]
    distance = g.length(g.flat(blade) - g.flat(puck[:, :3]))
    touches = (h[:, side, 0] > 0.5) & (h[:, side, 1] > 0.003)
    result = dict(carries=0, near=0, misses=0, highMiss=0, lowPuckHighMiss=0, highTouch=0)
    for start, t in bursts(owner == 5 - side):
        if t - start < 8 or t + 15 > len(owner):
            continue
        result["carries"] += 1
        k = start + int(distance[start : t + 1].argmin())
        if distance[k] >= 0.38:
            continue
        result["near"] += 1
        high = blade[k, 1] > 0.22
        if touches[start : t + 1].any():
            result["highTouch"] += int(high)
        else:
            result["misses"] += 1
            result["highMiss"] += int(high)
            result["lowPuckHighMiss"] += int(high and puck[k, 1] < 0.13)
    return result


def events(hits, danger, owner, attacker):
    records = []
    for r in hits:
        if not r["beaten"]:
            continue
        t = r["tick"]
        if t <= 0 or owner[t - 1] != attacker:
            raise ValueError("Missing previous attacker control")
        in_time = t + 100 <= len(danger)
        records.append(
            dict(
                tick=t,
                underThreat=bool(danger[t - 1]),
                held=bool(r["held"]),
                recovered=bool(r["separated"] and r["held"]),
                cleared=bool(r["separated"] and not r["held"]),
                eligible1s=in_time,
                noReturn=bool(in_time and not (owner[t : t + 100] == attacker).any()),
            )
        )
    return records


def examine(row, raw, b, h, owner, i):
    """Preserve the established breakaway definition from review.skater."""
    j = 5 - i
    sign = 1 if i == 0 else -1
    name = "carrier" if row["meta"]["carrier"] == i else "defender"
    me = g.flat(b[:, i, 4:7])
    rival = g.flat(b[:, j, 4:7])
    speed = g.flat(b[:, j, 11:14])
    puck = raw[:, 4:10]
    target = np.array([0.0, -g.NET * sign])
    axis = target - rival
    axis /= g.length(axis)[:, None].clip(0.2)
    beaten = ((rival - me) * axis).sum(1) > 0.65
    threat = (speed * axis).sum(1) > 2.7
    gap = g.length(target - g.flat(puck[:, :3]))
    danger = beaten & threat & (gap < 25) & (owner == j)
    if int(danger.sum()) != row[name]["danger"]:
        raise ValueError("Breakaway clock changed")
    late = events(row["events"][name]["hits"], danger, owner, j)
    ga = bool(row[name]["ga"])
    guard = goal_threat(puck, owner, i)
    own = guard["ours"]
    risky = guard["carried"]
    exits = guard["away"] & ~guard["attack"]
    # If we collect in the slot, can we get the puck into space for
    # at least a quarter second? Do not count a goal against as an exit.
    centres = (gap < 5) & own
    safe = False
    if centres.any() and not ga:
        a = int(np.flatnonzero(centres)[0])
        length = 0
        for z, e in zip(exits[a : a + 150], guard["attack"][a : a + 150]):
            if e:
                break
            length = length + 1 if z else 0
            if length >= 25:
                safe = True
                break
    close = [e for e in late if e["underThreat"]]
    count = dict(
        shift=1,
        exposed=int(danger.any()),
        seconds=round(float(danger.sum()) * 0.01, 2),
        behindCheck=int(bool(late)),
        behindClear=int(any(e["cleared"] for e in late)),
        dangerCheck=int(bool(close)),
        dangerStrip=int(any(e["held"] for e in close)),
        dangerRecover=int(any(e["recovered"] for e in close)),
        dangerClear=int(any(e["cleared"] for e in close)),
        dangerClearLasting=int(any(e["cleared"] and e["noReturn"] for e in close)),
        collecting=int(centres.any()),
        escaped=int(safe),
        carryingIn=int(risky.any()),
        carryingTicks=int(risky.sum()),
        goalAgainst=int(ga),
        goalFor=row[name]["gf"],
        atLine=int(ga and own[-1]),
        nearLine=int(ga and own[-25:].any()),
    )
    count.update(approach(owner, puck, b, h, i))
    return dict(count=count, late=late)


def audit(label, source, records):
    rows = json.loads((records / (label + "All.json")).read_bytes())["byStart"]
    recount.check_set(rows, label)
    total = {role: Counter() for role in ("carrier", "defender")}
    data = {}
    for key, row in rows.items():
        root = source / label / key
        if json.loads((root / "duel.json").read_bytes()) != row["meta"]:
            raise ValueError("Mismatched game")
        with np.load(root / "tape.npz", allow_pickle=False) as f:
            raw = f["ticks"]
            frames = [SimpleNamespace(b=b, f=f) for b, f in zip(f["b"], f["f"], strict=True)]
        b, h = score.samples(frames, raw)
        owner = score.custody(raw[:, 4:10], b, h)
        data[key] = {}
        for role in total:
            i = row["meta"]["carrier"]
            data[key][role] = record = examine(row, raw, b, h, owner, i if role == "carrier" else 5 - i)
            total[role].update(record["count"])
    return dict(summary=total, byStart=data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "records", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("sets", nargs="+")
    a = p.parse_args()
    result = {}
    for label in a.sets:
        d = audit(label, a.source, a.records)
        result[label] = d
        t = d["summary"]["defender"]
        print(
            label,
            *[
                t[k]
                for k in (
                    "exposed",
                    "behindCheck",
                    "behindClear",
                    "dangerCheck",
                    "dangerRecover",
                    "dangerClear",
                    "collecting",
                    "escaped",
                    "carryingIn",
                    "atLine",
                    "goalAgainst",
                )
            ],
            flush=True,
        )
    with a.dest.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False)
