"""Open a challenge with time left to steer. Only the current position and velocity qualify it."""

from pathlib import Path
import argparse
import numpy as np
from research import replays
from research.brain import starts as lib
from . import tight, pool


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
    # Will the two skaters enter the same lane if they maintain speed?
    delta = y[:, :2] - x[:, :2]
    rel = y[:, 2:4] - x[:, 2:4]
    dt = np.clip(-(delta * rel).sum(1) / np.maximum(0.05, (rel**2).sum(1)), 0, 0.88)
    miss = np.linalg.norm(delta + rel * dt[:, None], axis=1)
    ok = (
        (dt > 0.10)
        & (miss < 3.9)
        & (body - miss > 0.48)
        & (i % 5 != 4)
        & (near > 0.09)
        & (near < 0.61)
        & (slip < 6.8)
        & (p[:, 1] < 0.24)
        & (abs(p[:, 4]) < 2.9)
        & (rival > near + 0.22)
        & (rival > 1.9)
        & (rival < 11.0)
        & (y[:, 8] < 1.35)
        & (depth > 7)
        & (vel > 2.6)
        & (vel < 13.4)
        & (body >= 3.0)
        & (body < 9.5)
        & (np.where(i < 5, 1, -1) * p[:, 2] < 38)
        & (lib.boards(p[:, 0], p[:, 2]) > 0.15)
        & (lib.frame(p[:, 0], p[:, 2]) > 0.70)
    )
    kind = np.where((lead < -0.65) & (speed > 2.7), 0, np.where((lead > 1.15) & (speed > 2.4), 2, 1))
    return t[ok], i[ok], j[ok], kind[ok]


def collect(a):
    replays.ARRAYS = a.arrays
    data, eligible = tight.rows(pool.GROUPS["learn"], selector=samples)
    print("Eligible", np.bincount([r[3] for r in eligible], minlength=3))
    batch = pool.extract(data, eligible, a.arrays, "learn", a.count, 90, 617855)
    print(
        "Openings",
        len(batch["game"]),
        np.unique(batch["kind"], return_counts=True),
        "games",
        len(set(batch["game"])),
    )
    with a.out.open("xb") as f:
        np.savez_compressed(f, **batch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=60)
    collect(p.parse_args())
