"""Count the first dangerous rush by the opposing skater in each role.

Look at the whole chase from the instant the defender falls behind before
giving a missed check to the wrist. The policy has no access to this file.
"""

from pathlib import Path
import argparse
from types import SimpleNamespace
import json
import numpy as np
from phl_brains.ctu import geometry as g, score
from phl_brains.ctu.protocol import timing
from . import review


def rush(owner, x, b, h, tip, commands, i, events):
    j = 5 - i
    toward = np.array([0.0, g.NET * (1 if i else -1)])
    us, them, pu = g.flat(b[:, i, 4:7]), g.flat(b[:, j, 4:7]), g.flat(x[:, :3])
    uv, tv = g.flat(b[:, i, 11:14]), g.flat(b[:, j, 11:14])
    axis = g.unit(toward - them)
    lead = ((them - us) * axis).sum(1)
    pace = (tv * axis).sum(1)
    threat = (owner == j) & (lead > 0.65) & (pace > 2.7)
    start = next(((a, z) for a, z in review.bursts(threat) if z - a >= 15), None)
    if start is None:
        return None
    a, z = map(int, start)
    body = g.length(pu - us)
    blade = g.length(tip[:, i] - x[:, :3])
    # This is a geometric window. It says nothing about whether a useful
    # input still exists. Include the final contact if one ends this spell.
    r = slice(a, min(z + 1, len(x)))
    c = slice(a, z)
    contact = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    breaks = [d for d in events["hits"] if a <= d["tick"] <= z]
    behind = lead[a]
    speed = g.length(uv)
    d1 = int(a + np.argmin(body[r]))
    d2 = int(a + np.argmin(blade[r]))
    closing = ((uv - tv) * axis).sum(1)
    rmax = int(min(z, a + 50))
    action = commands[a:rmax]
    return dict(
        start=a,
        stop=z,
        lead=float(behind),
        atStart=float(body[a]),
        atBlade=float(blade[a]),
        body=float(body[d1]),
        blade=float(blade[d2]),
        end=float(body[z - 1]),
        tBody=d1,
        tBlade=d2,
        bodyTime=int((body[c] <= 3.05).sum()),
        handTime=int((blade[c] <= 1).sum()),
        contact=int(contact[r].any()),
        check=int(bool(breaks)),
        hold=int(any(d["held"] for d in breaks)),
        loose=int(any(d["separated"] and not d["held"] for d in breaks)),
        speed=float(speed[a]),
        opponent=float(g.length(tv)[a]),
        net=float(g.length(toward - pu)[a]),
        closing=float(closing[a:rmax].mean()),
        sprint=float(action[:, 2].mean()),
        forward=float(action[:, 1].mean()),
        pivot=float(action[:, 3].mean()),
        abrupt=int(speed[rmax - 1] < speed[a] - 1.5),
        earlier=int(a >= 40 and (body[a - 40 : a] <= 3.05).any()),
    )


def tally(root, records):
    rows = []
    for key, record in records.items():
        with np.load(root / key / "tape.npz", allow_pickle=False) as f:
            frames = [SimpleNamespace(b=u, f=v) for u, v in zip(f["b"], f["f"], strict=True)]
            t = f["ticks"]
            u = f["commands"]
        steps = [timing(n) for n in range(len(u))]
        if len(t) != sum(steps) or record["ticks"] != len(t):
            raise ValueError("Wrong timebase")
        commands = np.repeat(u, steps, axis=0)
        b, h = score.samples(frames, t)
        x = t[:, 4:10]
        owner = score.custody(x, b, h)
        tip = g.blade(b)[0]
        for role in ("defender", "carrier"):
            i = record["meta"]["carrier"] ^ (5 if role == "defender" else 0)
            d = rush(owner, x, b, h, tip, commands[:, i], i, record["events"][role])
            if d:
                rows.append(dict(key=key, seat=role, kind=record["meta"]["kind"], **d))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "report", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data = json.loads(a.report.read_bytes())["byStart"]
    rows = tally(a.root, data)
    with a.dest.open("x") as f:
        json.dump(rows, f, allow_nan=False)
    for role in ("defender", "carrier"):
        r = [d for d in rows if d["seat"] == role]
        print(
            role,
            len(r),
            "body",
            sum(d["body"] <= 3.05 for d in r),
            "blade",
            sum(d["blade"] <= 1 for d in r),
            {name: sum(d[name] for d in r) for name in ("contact", "check", "hold", "loose", "earlier")},
        )
