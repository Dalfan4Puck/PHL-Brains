"""Read only uninterrupted action/outcome windows in the human skating lessons."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research.teamplay.lessons import features as view
from .stride import encode, features

GAMES = (*range(59, 85), *range(90, 105))
DEV = (65, 76, 81, 94, 101)


def from_game(source, game):
    from research.brain.corpus import BODY, PUCK

    if game not in GAMES:
        raise ValueError("Not in the teaching split")
    with np.load(source / f"G{game:03d}.npz", allow_pickle=False) as file:
        d = dict(file)
    b = d["body"] * BODY
    p = d["puck"] * PUCK
    st = d["start"]
    count = 0
    for seat in (0, 1, 2, 3, 5, 6, 7, 8):
        body = b[:, seat]
        keys = d["keys"][:, seat].astype("i4")
        time = np.arange(len(body))
        roster = np.searchsorted(st[1:], time, side="right")
        valid = (
            (time >= st[roster] + 1)
            & (time + 24 < st[roster + 1])
            & (np.linalg.norm(p[:, [0, 2]] - body[:, :2], axis=1) < 5.0)
            & (p[:, 1] < 0.65)
            & (keys & 8 == 0)
        )
        t = np.flatnonzero(valid)
        if not len(t):
            continue
        h = d["hand"][roster[t], seat].astype("f")
        obs = np.zeros((len(t), 20), "f")
        obs[:, :13] = body[t]
        obs[:, 16:20] = (keys[t, None] >> np.arange(4)) & 1
        sign = 1 if seat < 5 else -1
        o = view(p[t], obs, h, sign)
        heading = body[t - 1, 4:6] * [-sign, sign]
        x = features(o, heading)
        next_indices = t[:, None] + np.arange(4)
        raw = d["order"][next_indices, seat if seat < 5 else seat - 1].astype("i4")
        seq = np.stack(
            [((raw >> 4 & 3) - 1) * h[:, None], (raw >> 6 & 3) - 1, raw & 1, raw >> 1 & 1, raw >> 2 & 1],
            axis=-1,
        )
        ids = encode(seq.reshape(-1, 5)).reshape(-1, 4)
        k = np.arange(len(t))
        top = (ids[:, :, None] == ids[:, None, :]).sum(2).argmax(1)
        dominant = ids[k, top]
        future = t[:, None] + np.arange(1, 25)
        own = d["owner"][future] == seat
        pace = np.linalg.norm(body[future, 2:4], axis=2)
        progress = (body[t + 24, 1] - body[t, 1]) * sign
        alive = (keys[t + 24] & 8) == 0
        follow = np.mean(own * pace.clip(0, 8) / 8, axis=1)
        peak = own.mean(1)
        weights = 0.12 + alive * (0.36 * peak + 1.56 * follow + 0.36 * progress.clip(0, 4) / 4 * peak)
        targets = np.column_stack([peak, follow, pace[:, -1].clip(0, 10) / 10, progress.clip(-6, 6) / 6])
        steady = (ids == dominant[:, None]).mean(1)
        count += len(t)
        yield x, dominant, weights * steady, targets
    if not count:
        raise ValueError("Empty replay")


def make(source, dest):
    groups = []
    for g in GAMES:
        rec = list(from_game(source, g))
        for x, j, w, y in rec:
            groups.append((x, j, w.astype("f"), y.astype("f"), np.full(len(j), g, "u1")))
    out = {
        k: np.concatenate(v)
        for k, v in zip(("x", "j", "w", "y", "game"), zip(*groups, strict=True), strict=True)
    }
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Non-finite example")
    with dest.open("xb") as f:
        np.savez(f, **out)
    print(len(out["x"]), len(set(out["game"])), np.round(out["y"].mean(0), 3))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    make(a.source, a.out)
