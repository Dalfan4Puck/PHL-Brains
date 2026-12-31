"""Find natural, reachable stick contests in the original 30 Hz games.

The defender has room to reach the puck without first winning a whole race.
Follow the ordinary movement, whistle and split rules in the starts library.
"""

import argparse
from pathlib import Path

import numpy as np
from research import replays
from research.brain import starts as lib
from . import pool


def samples(game, part, closed):
    """Return rows for a continuous, full-strength stretch. No future contact required."""
    p, b = game.puck[part], game.body[part]
    t = np.arange(lib.HZ + 4, len(p) - lib.HZ // 2)
    t = t[~closed[part][t]]
    if not len(t):
        return
    p, b = p[t], b[t]
    row = np.arange(len(t))
    dist = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2)
    i = dist.argmin(1)
    near = dist[row, i]
    j = (
        dist + 1000 * ((np.arange(10) < 5) == (i[:, None] < 5)) + 1000 * (np.arange(10) % 5 == 4)
    ).argmin(1)
    rival = dist[row, j]
    x, y = b[row, i], b[row, j]
    body = np.linalg.norm(x[:, :2] - y[:, :2], axis=1)
    slip = np.linalg.norm(x[:, 2:4] - p[:, [3, 5]], axis=1)
    vel = np.linalg.norm(x[:, 2:4], axis=1)
    net = np.column_stack([-p[:, 0], np.where(i < 5, lib.NET, -lib.NET) - p[:, 2]])
    depth = np.linalg.norm(net, axis=1)
    forward = net / depth[:, None].clip(0.01)
    lead = ((y[:, :2] - x[:, :2]) * forward).sum(1)
    speed = (x[:, 2:4] * forward).sum(1)
    ok = (
        (i % 5 != 4)
        & (near > 0.09)
        & (near < 0.53)
        & (slip < 6)
        & (p[:, 1] < 0.24)
        & (abs(p[:, 4]) < 2.9)
        & (rival > near + 0.22)
        & (rival > 0.43)
        & (rival < 1.72)
        & (y[:, 8] < 0.65)
        & (depth > 5)
        & (vel > 2.6)
        & (vel < 13.4)
        & (body >= 0.95)
        & (np.where(i < 5, 1, -1) * p[:, 2] < 38)
        & (lib.boards(p[:, 0], p[:, 2]) > 0.15)
        & (lib.frame(p[:, 0], p[:, 2]) > 0.70)
    )
    kind = np.where((lead < -0.65) & (speed > 2.7), 0, np.where((lead > 1.15) & (speed > 2.4), 2, 1))
    return t[ok], i[ok], j[ok], kind[ok]


def rows(numbers, excluded=(), distance=180, selector=samples):
    result = []
    for n in numbers:
        g = replays.load(f"G{n:03d}")
        closed = lib.reserved(g)
        for d in excluded:
            for t in d["tick"][d["game"] == n]:
                t = int(t)
                closed[max(t - distance + 1, 0) : t + distance] = True
        for k, part in enumerate(g.stretches()):
            if part.stop - part.start < 3 * lib.HZ:
                continue
            q = selector(g, part, closed)
            if q is None:
                continue
            t, i, j, tactic = q
            result.extend(
                (n, int(g.start[k] + at), g.hand[k], int(a), int(b), int(c))
                for at, a, b, c in zip(t, i, j, tactic)
            )
    if not result:
        raise ValueError("No eligible plays")
    d = {key: np.stack([r[w] for r in result]) for w, key in enumerate(("game", "tick", "hand"))}
    entries = [(k, *r[3:]) for k, r in enumerate(result)]
    return d, entries


def mine(args):
    replays.ARRAYS = args.arrays
    if args.dest.exists():
        raise FileExistsError(args.dest)
    old = (
        [
            pool.load(args.exclude / (name + ".npz"), name)
            for name in ("check", "probe", "return", "rematch", "screen", "angle")
        ]
        if args.group == "angle"
        else []
    )
    d, c = rows(pool.GROUPS[args.group], old, args.apart)
    print("Eligible frames", np.bincount([r[3] for r in c], minlength=3), flush=True)
    batch = pool.extract(d, c, args.arrays, args.group, args.count, args.apart, 438212)
    print(
        "Openings",
        len(batch["game"]),
        np.unique(batch["kind"], return_counts=True),
        "source games",
        len(set(batch["game"])),
        flush=True,
    )
    with args.dest.open("xb") as f:
        np.savez_compressed(f, **batch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("group", choices=("learn", "angle"))
    p.add_argument("dest", type=Path)
    p.add_argument("--count", type=int, default=42)
    p.add_argument("--apart", type=int, default=90)
    p.add_argument("--exclude", type=Path)
    a = p.parse_args()
    if a.count < 1 or a.apart < 34 or (a.group == "angle" and a.exclude is None):
        p.error("Need count > 0, at least 34 frames apart and an exclusion folder for development")
    mine(a)
