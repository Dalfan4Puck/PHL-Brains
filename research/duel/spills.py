"""Inspect the first break in a recovered hold. A break in measured control need not be a steal."""

import argparse
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
from phl_brains.ctu import score, geometry as g


def reasons(t, owner, b, h, puck, i):
    if not (0 < t < len(owner) and owner[t - 1] == i and owner[t] != i):
        raise ValueError("Expected the first break after possession")
    contact = (h[..., 0] > 0) & (h[..., 1] > 0.003)
    blocked = (h[..., 6:8] > 0).any((1, 2))
    last = int(np.flatnonzero((blocked | contact.any(1))[: t + 1])[-1])
    at = b[t, i]
    gap = float(g.length(g.blade(at)[0] - puck[t, :3]))
    slip = float(g.length(g.flat(at[11:14] - puck[t, 3:6])))
    out = []
    if blocked[last]:
        out.append("body")
    if contact[last, 5 - i]:
        out.append("opponent")
    if np.any(contact[last, [4, 9]]):
        out.append("goalie")
    if t - last > 30:
        out.append("time")
    if gap >= 0.88:
        out.append("reach")
    if slip >= 8:
        out.append("speed")
    if at[3] >= 0.5:
        out.append("fall")
    if puck[t, 1] >= 0.5:
        out.append("height")
    if not out:
        raise ValueError("Unexplained loss")
    return out, gap, slip, t - last


def examine(folder, r, role):
    with np.load(folder / "tape.npz", allow_pickle=False) as f:
        raw = f["ticks"]
        frames = [SimpleNamespace(b=m, f=p) for m, p in zip(f["b"], f["f"], strict=True)]
    meta = json.loads((folder / "duel.json").read_bytes())
    i = meta["carrier"] if role == "carrier" else 5 - meta["carrier"]
    b, h = score.samples(frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    start = r["start"]
    t = start + r["hold"]
    if (owner[start:t] != i).any() or start + r["available"] != len(owner):
        raise ValueError("Wrong recovery")
    if t == len(owner):
        return dict(end=t, why=["end"])
    why, gap, slip, age = reasons(t, owner, b, h, puck, i)
    stop = min(t + 100, len(owner))

    def gap_to(mask):
        w = np.flatnonzero(mask[t:stop])
        return int(w[0]) if len(w) else -1

    contact = (h[..., 0] > 0) & (h[..., 1] > 0.003)
    retake = gap_to(owner == i)
    other = gap_to(owner == 5 - i)
    nextus = gap_to(contact[:, i])
    nextthem = gap_to(contact[:, 5 - i])
    dist = g.length(g.blade(b[:, i])[0] - puck[:, :3])
    forward = g.body_axes(b[:, i])[1]
    line = g.flat(puck[:, :3] - b[:, i, 4:7])
    along = (forward * line).sum(1)
    speed = g.length(g.flat(b[:, i, 11:14]))
    later = min(t + 30, len(owner) - 1)
    return dict(
        end=t,
        why=why,
        gap=round(gap, 3),
        slip=round(slip, 3),
        age=age,
        seen=stop - t,
        foreAft=round(float(along[t]), 3),
        speed=round(float(speed[t]), 3),
        past=round(float(along[later]), 3),
        nextGap=round(float(dist[later]), 3),
        other=other,
        retake=retake,
        fresh=nextus,
        rival=nextthem,
    )


def measure(source, transitions):
    rows = json.loads(transitions.read_bytes())
    return {
        tag: {k: examine(source / tag / k, r, rows["role"]) for k, r in table.items()}
        for tag, table in zip(rows["series"], rows["details"], strict=True)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "transitions", "dest"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    out = measure(args.source, args.transitions)
    with args.dest.open("x") as f:
        json.dump(out, f, allow_nan=False, indent=2)
