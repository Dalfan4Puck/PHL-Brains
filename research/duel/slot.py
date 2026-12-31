"""Retrieve defensive-zone practice from real approaches to goal.

The focus is the attacking side by territory. Either skater or neither
may have the puck. There is no selection on a future goal or touch.
"""

import argparse
from pathlib import Path
import numpy as np
from research import replays
from research.brain import starts as lib
from . import tight, pool


def pressure(game, part, closed):
    b, p = game.body[part], game.puck[part]
    t = np.arange(lib.HZ + 4, len(p) - lib.HZ // 2)
    t = t[~closed[part][t]]
    if not len(t):
        return
    b, p = b[t], p[t]
    depth = lib.NET - abs(p[:, 2])
    direction = np.sign(p[:, 2])
    width = abs(p[:, 0])
    slot = (
        (depth > 0.45)
        & (depth < 8)
        & (width < np.minimum(6.8, 3.3 + 0.48 * depth))
        & (p[:, 1] < 0.42)
        & (abs(p[:, 4]) < 4)
        & (p[:, 5] * direction > -1.8)
        & (np.linalg.norm(p[:, 3:], axis=1) < 15)
    )
    p, b, t = p[slot], b[slot], t[slot]
    if not len(t):
        return
    sign = direction[slot]
    z = p[:, [0, 2]]
    vel = p[:, [3, 5]]
    tips = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2)
    at = np.linalg.norm(b[:, :, :2] - z[:, None], axis=2)
    soon = np.linalg.norm(b[:, :, :2] + b[:, :, 2:4] * 0.26 - (z + vel * 0.26)[:, None], axis=2)
    order = np.minimum(tips, at + 0.2) + 0.14 * at + 0.25 * soon
    order[:, [4, 9]] = np.inf
    attack = (sign[:, None] > 0) == (np.arange(10) < 5)
    u = np.arange(len(t))
    i = np.argmin(order + 1000 * ~attack, 1)
    j = np.argmin(order + 1000 * attack, 1)
    x, y = b[u, i], b[u, j]
    focus = at[u, i]
    rival = at[u, j]
    distance = np.linalg.norm(x[:, :2] - y[:, :2], axis=1)
    pressure = focus < 10
    running = (np.linalg.norm(y[:, 2:4], axis=1) < 13.5) & (np.linalg.norm(x[:, 2:4], axis=1) < 13.5)
    near = (rival < 5.4) & ((soon[u, j] < 4.1) | (tips[u, j] < 1.35))
    good = running & pressure & near & (distance > 0.95) & (lib.frame(p[:, 0], p[:, 2]) > 0.6)
    net = np.column_stack([-p[:, 0], sign * lib.NET - p[:, 2]])
    axis = net / np.linalg.norm(net, axis=1)[:, None].clip(0.1)
    lead = ((y[:, :2] - x[:, :2]) * axis).sum(1)
    k = np.where(lead < -0.65, 0, np.where(lead > 1.15, 2, 1))
    return t[good], i[good], j[good], k[good]


def build(args):
    replays.ARRAYS = args.arrays
    if args.dest.exists():
        raise FileExistsError(args.dest)
    checks = []
    practice = args.group == "learn"
    if not practice:
        if args.exclude is None:
            raise ValueError("Provide earlier starts to reserve their source frames")
        for tag in ("check", "probe", "return", "rematch", "screen", "angle", "live38"):
            checks.append(pool.load(args.exclude / (tag + ".npz"), "angle" if tag == "live38" else tag))
    apart = 70 if practice else 180
    d, entries = tight.rows(pool.GROUPS[args.group], checks, apart, pressure)
    print("Candidate frames", np.bincount([x[3] for x in entries], minlength=3), flush=True)
    q = pool.extract(d, entries, args.arrays, args.group, 40 if practice else 6, apart, 440019)
    print(
        "Positions",
        len(q["game"]),
        "kinds",
        np.unique(q["kind"], return_counts=True),
        "by game",
        np.unique(q["game"], return_counts=True),
        flush=True,
    )
    with args.dest.open("xb") as f:
        np.savez_compressed(f, **q)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("group", choices=("learn", "angle"))
    p.add_argument("dest", type=Path)
    p.add_argument("--exclude", type=Path)
    build(p.parse_args())
