"""Take natural races, without future labels, on the training games only."""

import argparse
from pathlib import Path
import numpy as np
from research.brain import starts as lib
from . import pool

SALT = 102871
KINDS = ("boards", "close race", "open ice")


def candidates(d):
    rows = np.flatnonzero(np.isin(d["game"], pool.GROUPS["learn"]) & d["even"])
    p = d["puck"][rows, 0] / lib.SCALE["puck"]
    b = d["body"][rows, 0] / lib.SCALE["body"]
    gap = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=-1)
    rel = b[:, :, :2] - p[:, None, [0, 2]]
    dist = np.linalg.norm(rel, axis=-1)
    wall = lib.boards(p[:, 0], p[:, 2])
    rank = np.minimum(gap, dist + 0.20) + 0.16 * dist
    red = rank[:, :4].argmin(1)
    blue = 5 + rank[:, 5:9].argmin(1)
    t = np.arange(len(rows))
    reach = np.stack((dist[t, red], dist[t, blue]), 1)
    ok = (
        (p[:, 1] < 0.32)
        & (np.abs(p[:, 4]) < 3.5)
        & (np.linalg.norm(p[:, [3, 5]], axis=1) <= 14)
        & (np.abs(p[:, 2]) <= lib.NET - 7)
        & (wall > 0.12)
        & (dist.min(1) > 1.8)
        & (gap.min(1) > 1.15)
        & (reach.max(1) < 12)
        & (reach.min(1) < 6)
        & (np.linalg.norm(rel[t, red] - rel[t, blue], axis=-1) > 1.4)
    )
    # Pick the side with a fair chance of reaching the puck, without knowing
    # which of them actually touched it in the replay. Randomize close races.
    delta = reach[:, 0] - reach[:, 1]
    coin = np.random.default_rng(SALT).integers(0, 2, size=len(t))
    side = np.where(np.maximum(*reach.T) < 6.8, coin, (delta > 0).astype(int))
    focus = np.where(side == 0, red, blue)
    other = np.where(side == 0, blue, red)
    kind = np.where(wall < 3, 0, np.where(abs(delta) < 1.7, 1, 2))
    return [(int(rows[k]), int(focus[k]), int(other[k]), int(kind[k])) for k in np.flatnonzero(ok)]


def select(arrays, folder, dest):
    games = pool.GROUPS["learn"]
    path = folder / "moments.npz"
    if not path.is_file():
        from research import replays

        replays.ARRAYS = arrays
        lib.build(folder, games=games, quiet=True)
    with np.load(path, allow_pickle=False) as f:
        d = {key: f[key] for key in ("game", "tick", "puck", "body", "hand", "even")}
    if set(d["game"]) != set(games):
        raise ValueError("Use a separate training library")
    entries = candidates(d)
    if not entries:
        raise ValueError("No free pucks")
    q = pool.extract(d, entries, arrays, "learn", 48, 45, SALT)
    q["kind"] = np.asarray([KINDS[pool.KINDS.index(k)] for k in q["kind"]])
    if set(q["game"]) != set(games):
        raise ValueError("Missing a game")
    for n in games:
        ticks = np.sort(q["tick"][q["game"] == n])
        if len(ticks) > 48 or np.any(np.diff(ticks) < 45):
            raise ValueError("Overlapping starts")
    print(
        "starts",
        len(q["tick"]),
        "held",
        sum(q["game"] % 7 == 0),
        np.unique(q["kind"], return_counts=True),
        np.bincount(q["focus"] // 5),
    )
    with dest.open("xb") as f:
        np.savez_compressed(f, **q)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("arrays", "folder", "dest"):
        ap.add_argument(key, type=Path)
    select(**vars(ap.parse_args()))
