"""Anticipate the next human rush from the shared, delayed view of a carrier."""

import argparse
from pathlib import Path

import numpy as np
from research import replays

from . import battles, pace, pool, separation as sep

AHEAD = (4, 8, 14)
WIDTH = 16
LEARN = tuple(k for k in pool.GROUPS["learn"] if k % 7)


def planar(blade):
    return blade[..., [7, 9]]


def targets(game, t, i, j, hand, delay):
    """Targets only. Express all movement in the earlier skater's coordinate frame."""
    b = game.body[t, i]
    c = game.body[t + delay, i]
    d = game.body[t + delay, j]
    p = game.puck[t]
    q = game.puck[t + delay]
    flip = np.column_stack([hand, np.ones(len(t), "f")])

    def xy(v):
        return pace.frame(b, v) * flip

    def length(v):
        return np.linalg.norm(v, axis=-1)

    mine = planar(c) - c[:, :2]
    theirs = planar(d) - c[:, :2]
    puck = q[:, [0, 2]] - c[:, :2]
    y = np.column_stack(
        [
            xy(c[:, 2:4] - b[:, 2:4]),
            xy(mine - (planar(b) - b[:, :2])),
            c[:, 8] - b[:, 8],
            xy(d[:, :2] - c[:, :2]),
            xy(theirs - puck),
            xy(puck - (p[:, [0, 2]] - b[:, :2])),
            q[:, 1] - p[:, 1],
            length(puck - mine),
            length(puck - theirs),
            length(c[:, :2] - d[:, :2]),
            (np.sign(mine[:, 0] * b[:, 5] - mine[:, 1] * b[:, 4]) * hand),
        ]
    ).astype("f")
    if y.shape != (len(t), WIDTH) or not np.isfinite(y).all():
        raise ValueError("Invalid movement target")
    return y


def windows(game):
    for tick, skater, views, role, _ in sep.play(game, paths=True):
        own = role == 1
        if not own.any():
            continue
        t, i = tick[own], skater[own]
        o = [a[own] for a in views]
        x = sep.inputs(*o)
        h = o[0][:, 10]
        # The same opponent as the original delayed sensor. Do not
        # switch to whoever got closest to the puck in the future.
        seats = (5 - 5 * (i // 5))[:, None] + np.arange(4)
        past = game.body[(t - battles.DELAY)[:, None], seats, :2]
        gap = np.linalg.norm(past - game.body[t, i, :2][:, None, :], axis=-1)
        j = seats[np.arange(len(t)), gap.argmin(1)]
        rival = game.body[t - battles.DELAY, j]
        body = game.body[t, i]
        if not (
            np.array_equal(pace.frame(body, rival[:, :2] - body[:, :2]), o[0][:, 80:82])
            and np.array_equal(pace.frame(body, planar(rival) - body[:, :2]), o[0][:, 86:88])
        ):
            raise ValueError("A different opponent is visible")
        y = np.column_stack([targets(game, t, i, j, h, k) for k in AHEAD])
        yield dict(
            x=x, y=y, game=np.full(len(t), int(game.id[1:]), "i4"), tick=t, skater=i, opponent=j, hand=h
        )


def build(arrays, output):
    replays.ARRAYS = arrays
    rows = []
    for k in LEARN:
        game = replays.load(f"G{k:03d}")
        if game.build != "1572":
            raise ValueError("Wrong game build")
        parts = list(windows(game))
        rows += parts
        print(k, sum(len(r["x"]) for r in parts), flush=True)
    data = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    if set(data["game"]) != set(LEARN) or not np.isfinite(data["x"]).all():
        raise ValueError("Wrong replay pool")
    print(len(data["x"]), len(LEARN), np.unique(data["hand"], return_counts=True))
    with output.open("xb") as f:
        np.savez_compressed(f, **data, after=AHEAD)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("arrays", "output"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
