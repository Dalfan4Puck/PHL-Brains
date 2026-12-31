"""Sample imminent backchecks before contact. No future event enters the selector."""

import argparse
from pathlib import Path

import numpy as np
from research import replays
from research.brain import starts as lib
from . import pool, tight


def approach(p, a):
    """Closest projected approach within two to six future requests.

    Compare the current blade, the blade moving with the defender, and a
    short continuation of its swing. Limit the swing extrapolation to 70 ms.
    """
    r = np.arange(len(p))
    dist = np.linalg.norm(a[:, :, 7:10] - p[:, None, :3], axis=2)
    i = dist.argmin(1)
    rival = (np.arange(10) < 5) != (i[:, None] < 5)
    legal = rival & (np.arange(10) % 5 != 4)
    j = np.where(legal, dist, 1e4).argmin(1)
    x, y = a[r, i], a[r, j]
    net = np.column_stack([-x[:, 0], np.where(i < 5, lib.NET, -lib.NET) - x[:, 1]])
    zone = np.linalg.norm(net, axis=1)
    line = net / zone[:, None].clip(0.01)
    delta = x[:, :2] - y[:, :2]
    rate = x[:, 2:4] - y[:, 2:4]
    depth = (line * delta).sum(1)
    advance = (line * x[:, 2:4]).sum(1)
    trend = (line * rate).sum(1)
    puck = p[:, [0, 2]]
    velocity = 0.68 * p[:, [3, 5]] + 0.32 * x[:, 2:4]
    stick = y[:, [7, 9]] - puck
    drift = y[:, 2:4] - velocity
    flick = y[:, [10, 12]] - y[:, 2:4]
    near = dist[r, i]
    gap = dist[r, j]
    slip = np.linalg.norm(x[:, 2:4] - p[:, [3, 5]], axis=1)
    possible = np.zeros(len(r), bool)
    for t in (0.07, 0.13, 0.20):
        body = np.linalg.norm(y[:, :2] - puck + t * drift, axis=1)
        blade = stick + t * drift
        reach = np.minimum(np.linalg.norm(blade, axis=1), np.linalg.norm(blade + 0.07 * flick, axis=1))
        possible |= (depth + t * trend > 0.48) & (reach < 0.55 + 3.9 * t) & (body < 2.75)
    ok = (
        (i % 5 != 4)
        & (near > 0.08)
        & (near < 0.54)
        & (slip < 6.1)
        & (gap > np.maximum(0.55, near + 0.25))
        & (gap < 2.60)
        & (p[:, 1] < 0.24)
        & (abs(p[:, 4]) < 2.9)
        & (zone > 5.2)
        & (zone < 62)
        & (advance > 2.35)
        & (depth > -1.25)
        & (np.linalg.norm(delta, axis=1) >= 0.98)
        & (y[:, 8] < 0.76)
        & (lib.boards(p[:, 0], p[:, 2]) > 0.15)
        & (lib.frame(p[:, 0], p[:, 2]) > 0.73)
        & (np.where(i < 5, 1, -1) * p[:, 2] < 38)
        & possible
    )
    return ok, i, j, np.where((depth > 0.65) & (advance > 2.7), 0, 1)


def samples(game, part, closed):
    t = np.arange(lib.HZ + 4, len(game.puck[part]) - lib.HZ // 2)
    t = t[~closed[part][t]]
    if not len(t):
        return
    ok, i, j, kind = approach(game.puck[part][t], game.body[part][t])
    return t[ok], i[ok], j[ok], kind[ok]


def collect(arrays, out):
    replays.ARRAYS = arrays
    d, rows = tight.rows(pool.GROUPS["learn"], selector=samples)
    print("Eligible", np.bincount([row[3] for row in rows], minlength=3), flush=True)
    q = pool.extract(d, rows, arrays, "learn", 100, 35, 801297)
    print("Selected", len(q["game"]), np.unique(q["kind"], return_counts=True), len(set(q["game"])))
    with out.open("xb") as f:
        np.savez_compressed(f, **q)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    collect(args.arrays, args.out)
