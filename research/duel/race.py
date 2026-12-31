"""Replay the start of an opposing rush and change only the defending stride."""

from pathlib import Path
import argparse
import numpy as np
from research import replays
from research.brain import starts as lib
from . import tight, pool


def samples(game, part, closed):
    t = np.arange(lib.HZ + 4, len(game.puck[part]) - lib.HZ // 2)
    t = t[~closed[part][t]]
    if not len(t):
        return
    p = game.puck[part][t]
    a = game.body[part][t]
    d = np.linalg.norm(a[:, :, 7:10] - p[:, None, :3], axis=2)
    r = np.arange(len(p))
    i = d.argmin(1)
    rival = (np.arange(10) < 5) != (i[:, None] < 5)
    legal = rival & (np.arange(10) % 5 != 4)
    j = np.where(legal, d, 1e4).argmin(1)
    x, y = a[r, i], a[r, j]
    goal = np.column_stack([-x[:, 0], np.where(i < 5, lib.NET, -lib.NET) - x[:, 1]])
    zone = np.linalg.norm(goal, axis=1)
    line = goal / zone[:, None].clip(0.01)
    delta = x[:, :2] - y[:, :2]
    rate = x[:, 2:4] - y[:, 2:4]
    depth = (line * delta).sum(1)
    advance = (line * x[:, 2:4]).sum(1)
    trend = (line * rate).sum(1)
    # Accept the current rush and the moment before the attacker gets ahead.
    # Includes side contact and clean breakaways, even when the carrier might
    # simply lose the puck without our intervention.
    closest = (-(delta * rate).sum(1) / ((rate**2).sum(1) + 0.1)).clip(0, 0.65)
    miss = np.linalg.norm(delta + closest[:, None] * rate, axis=1)
    pursuit = np.linalg.norm(y[:, :2] - p[:, [0, 2]], axis=1)
    slip = np.linalg.norm(x[:, 2:4] - p[:, [3, 5]], axis=1)
    ok = (
        (i % 5 != 4)
        & (d[r, i] > 0.075)
        & (d[r, i] < 0.64)
        & (slip < 6.9)
        & (d[r, j] > 1.0)
        & (d[r, j] > d[r, i] + 0.45)
        & (p[:, 1] < 0.28)
        & (abs(p[:, 4]) < 3.0)
        & (zone > 5.7)
        & (zone < 58)
        & (depth > -2.1)
        & (depth < 4.3)
        & (advance > 2.35)
        & (depth + 0.40 * trend > -0.90)
        & (miss < 4.9)
        & (pursuit > 2.65)
        & (pursuit < 8.7)
        & (np.linalg.norm(delta, axis=1) > 1.58)
        & (y[:, 8] < 1.6)
        & (lib.boards(p[:, 0], p[:, 2]) > 0.15)
        & (lib.frame(p[:, 0], p[:, 2]) > 0.77)
        & (np.where(i < 5, 1, -1) * p[:, 2] < 38)
    )
    kind = np.where((depth > 0.65) & (advance > 2.7), 0, np.where(depth < -0.4, 2, 1))
    return t[ok], i[ok], j[ok], kind[ok]


def collect(a):
    replays.ARRAYS = a.arrays
    d, rows = tight.rows(pool.GROUPS["learn"], selector=samples)
    print("Eligible", np.bincount([row[3] for row in rows], minlength=3), flush=True)
    q = pool.extract(d, rows, a.arrays, "learn", 60, round(0.75 * lib.HZ), 753899)
    print("Selected", len(q["game"]), np.unique(q["kind"], return_counts=True), len(set(q["game"])))
    with a.out.open("xb") as f:
        np.savez_compressed(f, **q)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("out", type=Path)
    collect(p.parse_args())
