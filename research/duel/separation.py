"""Observe the turn before sticks collide. Real contested rushes, in the same frame as the learner."""

import argparse
from pathlib import Path
import json
import numpy as np
from phl_brains.ctu import geometry
from research import replays
from . import battles, pace, pool

DELAYS = (2, 5, 8, 11)
END = 15
KEEP = 9.5
BASE = 83
SOLO = 24
OTHER = 18
N = BASE + SOLO + OTHER


def view(game, t, i, j):
    b = game.body[t, i]
    h = game.hand[np.searchsorted(game.start, t, side="right") - 1, i]
    side = np.where(i < 5, 1.0, -1.0).astype("f")
    o = battles.local(h, b, game.puck[t], game.body[t - battles.DELAY, j])
    o[:, 2] = battles.length(b[:, 2:4])
    o[:, 5] = b[:, 6]
    o[:, 6:10] = game.flag[t, i, :4]
    o[:, 13:15] = pace.frame(b, np.stack([side * 0, side], 1))
    for column, k in ((30, 1), (33, -1)):
        center = np.stack([side * 0, side * (k * geometry.NET)], 1)
        o[:, column : column + 2] = pace.frame(b, center - b[:, :2])
    d, q = geometry.board(b[:, :2])
    o[:, 36] = d
    o[:, 37:39] = pace.frame(b, q)
    o[:, 39] = (o[:, 37:39] * o[:, 3:5]).sum(1)
    o[:, 29] = battles.length(b[:, 7:10] - game.puck[t, :3])
    return o


def inputs(o, one, three):
    """Always retain the goal, the wall, near body movement and the puck in the blind branch."""
    h = o[:, 10]
    flip = np.stack([h, np.ones_like(h)], 1)
    curved = (three[:, 13] * o[:, 14] - three[:, 14] * o[:, 13]) * 10 * h
    prev = (one[:, 13] * o[:, 14] - one[:, 14] * o[:, 13]) * 30 * h
    dest = o[:, 30:32] * flip
    axis = o[:, 13:15] * flip
    home = o[:, 33:35] * flip
    wall = o[:, 37:39] * flip
    p = o[:, 15:17] * flip

    def length(x):
        return np.linalg.norm(x, axis=-1, keepdims=True)

    def unit(x):
        return x / length(x).clip(0.2)

    def dot(x, y):
        return (x * y).sum(-1)

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    me = o[:, 3:5] * flip
    us = unit(me)
    w = o[:, 36]
    self_info = np.column_stack(
        [
            (o[:, 2] / 8),
            o[:, 5:9],
            axis,
            unit(dest),
            unit(home),
            length(home) / 45,
            length(dest) / 45,
            wall,
            o[:, 39] / 7,
            w / 10,
            np.exp(-w.clip(0) / 2),
            prev,
            curved,
            dot(axis, us),
            cross(axis, us),
            dot(unit(p), us),
            cross(unit(p), us),
        ]
    )
    rival = o[:, 84:86] * flip
    body = o[:, 80:82] * flip + 0.1 * rival
    stick = o[:, 86:88] * flip + 0.1 * rival
    rel = rival - me
    to_puck = stick - p
    intercept = (-dot(body, rel) / (dot(rel, rel) + 0.5)).clip(0, 0.9)
    gap = body + rel * intercept[:, None]
    them = np.column_stack(
        [
            body / 5,
            to_puck / 4,
            rel / 10,
            gap / 4,
            intercept,
            length(gap) / 4,
            dot(unit(body), us),
            cross(unit(body), us),
            dot(unit(rel), us),
            cross(unit(rel), us),
            dot(unit(rel), unit(body)),
            dot(axis, body) / 6,
            cross(axis, body) / 6,
            length(to_puck) / 6,
        ]
    )
    if self_info.shape[1] != SOLO or them.shape[1] != OTHER:
        raise ValueError("Unexpected geometry")
    return np.column_stack([battles.inputs(o, one, three), self_info, them]).clip(-7, 7).astype("f")


def keys(game, t, i):
    flags = game.flag[t, i]
    return flags[..., [4, 5, 0, 1, 2]]


def play(game, *, paths=False):
    b, p = game.body, game.puck
    flag = game.flag
    frame = np.arange(len(b))
    start = np.searchsorted(game.start, frame, side="right") - 1
    active = (frame >= game.start[start] + 6) & (frame + END < game.start[start + 1])
    d = battles.length(b[:, :, :2] - p[:, None, [0, 2]])
    reach = battles.length(b[:, :, 7:10] - p[:, None, :3])
    speed = battles.length(b[:, :, 2:4])
    slip = battles.length(b[:, :, 2:4] - p[:, None, [3, 5]])
    close = (reach < 0.88) & (slip < 8.0) & (p[:, None, 1] < 0.50) & (flag[:, :, 3] == 0)
    closest = np.argmin(reach, 1)
    second = np.partition(reach, 1)[:, 1]
    clear = (
        active
        & (closest % 5 != 4)
        & close[frame, closest]
        & (second > reach[frame, closest] + 0.12)
        & (second > 0.68)
    )
    for side in [0, 5]:
        rival = 5 - side
        us = np.arange(side, side + 4)
        them = np.arange(rival, rival + 4)
        # One opponent per play. The nearest skater to the carrier in the attacking half
        # of the pairing must also be the visible rival from the other side.
        own = closest // 5 == side // 5
        place = b[frame, closest, :2]

        def nearest(x, group, at):
            delta = b[at[:, None], group, :2] - x[:, None, :]
            return group[battles.length(delta).argmin(1)]

        checker = nearest(place, them, frame)
        support = nearest(place, us, frame)
        player = np.where(own, closest, support)
        rival_slot = np.where(own, checker, closest)
        later = np.maximum(0, frame - battles.DELAY)
        nearby = nearest(b[frame, player, :2], them, later)
        target = np.where(own, checker, support)
        opponents = battles.length(b[frame, player, :2] - b[frame, rival_slot, :2])
        outsider = reach.copy()
        outsider[frame, player] = np.inf
        outsider[frame, rival_slot] = np.inf
        live = (
            clear
            & (nearby == rival_slot)
            & (opponents < KEEP)
            & (d[frame, target] < 10.0)
            & (flag[frame, target, 3] == 0)
            & (speed[frame, player] < 14.5)
            & (speed[frame, rival_slot] < 14.5)
            & (outsider.min(1) > 1.5)
        )
        t = np.flatnonzero(live)
        if not len(t):
            continue
        i = player[t]
        j = rival_slot[t]
        a = [view(game, t - k, i, j) for k in [0, 1, 3]]
        x = inputs(*a)
        h = a[0][:, 10]
        tc = t[:, None] + np.array(DELAYS)
        u = keys(game, tc, i[:, None]).astype("i1")
        u[:, :, 0] *= h.astype("i1")[:, None]
        prev = keys(game, t, i).astype("i1")
        prev[:, 0] *= h.astype("i1")
        # A moving skater nearer the puck is only a training cue. No game contact claimed.
        future = t[:, None] + np.arange(1, END + 1)
        clean = outsider[future].min(2) > 1.0
        ours = close[future, i[:, None]]
        theirs = close[future, j[:, None]]
        useful = ours & ~theirs & clean & (speed[future, i[:, None]] > 3.5)
        denied = ~theirs & clean
        fresh = own[t]
        control = useful.mean(1)
        reward = np.where(fresh, control, 0.6 * control + 0.4 * denied.mean(1))
        quality = (0.48 + 1.6 * reward) * (0.45 + 0.55 * clean.mean(1))
        # Approaching a check with enough time to turn.
        k = a[0]
        rel = k[:, 84:86] - k[:, 3:5]
        d0 = k[:, 80:82] + 0.1 * k[:, 84:86]
        arriving = battles.length(d0 + 0.32 * rel) + 0.45 < battles.length(d0)
        role = np.where(fresh, 1, 2)
        if paths:
            yield t, i, a, role, opponents[t]
            continue
        yield dict(
            x=x,
            role=role.astype("i1"),
            u=u,
            previous=prev,
            weight=quality.astype("f"),
            distance=opponents[t],
            closing=arriving,
            game=np.full(len(t), int(game.id[1:]), "i4"),
        )


def collect(a):
    replays.ARRAYS = a.arrays
    rows = []
    for g in pool.GROUPS["learn"]:
        key = f"G{g:03d}"
        if not (a.arrays / (key + ".npz")).is_file():
            raise FileNotFoundError(key)
        game = replays.load(key)
        if game.build != "1572":
            raise ValueError("Wrong game build")
        part = list(play(game))
        rows += part
        print(key, sum(len(x["x"]) for x in part), flush=True)
    values = {k: np.concatenate([z[k] for z in rows]) for k in rows[0]}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite examples")
    print(len(values["game"]), np.unique(values["role"], return_counts=True), values["closing"].sum())
    meta = dict(rivalDelay=battles.DELAY, horizons=DELAYS, after=END)
    with a.out.open("xb") as f:
        np.savez_compressed(f, settings=np.frombuffer(json.dumps(meta).encode(), "u1"), **values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("out", type=Path)
    collect(p.parse_args())
