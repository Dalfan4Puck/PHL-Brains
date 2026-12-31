"""Observe hand paths in a skating frame. Match the live rival's delay."""

from pathlib import Path
import argparse
import json
import numpy as np

from research import replays
from . import pace, pool

FUTURE = (2, 4, 7)
PAST = 3
DELAY = 3
LIMIT = 4.2


def length(x):
    return np.linalg.norm(x, axis=-1)


def local(hand, b, p, opponent):
    """A small common subset of the league sensor. Rival is already delayed."""
    o = np.zeros((len(b), 92), "f")
    o[:, 10] = hand
    o[:, 3:5] = pace.frame(b, b[:, 2:4])
    o[:, 15:17] = pace.frame(b, p[:, [0, 2]] - b[:, :2])
    o[:, 17] = length(o[:, 15:17])
    o[:, 18] = p[:, 1]
    o[:, 19:21] = pace.frame(b, p[:, [3, 5]])
    o[:, 21] = p[:, 4]
    o[:, 24:26] = pace.frame(b, b[:, [7, 9]] - b[:, :2])
    o[:, 26] = b[:, 8]
    o[:, 27:29] = pace.frame(b, b[:, [10, 12]])
    o[:, 80:82] = pace.frame(b, opponent[:, :2] - b[:, :2])
    o[:, 82] = length(o[:, 80:82])
    o[:, 84:86] = pace.frame(b, opponent[:, 2:4])
    o[:, 86:88] = pace.frame(b, opponent[:, [7, 9]] - b[:, :2])
    return o


def pos(o):
    return o[..., [24, 25, 26]] * np.stack(
        [o[..., 10], np.ones_like(o[..., 10]), np.ones_like(o[..., 10])], -1
    )


def path(o, later):
    """Relative motion from now to the observed blade in each subsequent frame."""
    return pos(later) - pos(o)[:, None]


def inputs(now, one, three):
    """All positions in the corresponding moving body frame, mirrored to one hand."""
    hand = now[:, 10]
    flip = np.stack([hand, np.ones_like(hand)], -1)

    def vectors(x):
        p = x[:, 15:17] * flip
        blade = x[:, 24:26] * flip
        body = x[:, 80:82] * flip
        tip = x[:, 86:88] * flip
        return p, blade, body, tip

    p, blade, body, tip = vectors(now)
    pv = now[:, 19:21] * flip
    speed = now[:, 3:5] * flip
    rival = now[:, 84:86] * flip
    wrist = now[:, 27:29] * flip
    z = now[:, [18, 21, 26]]

    def relation(x):
        q, b, a, u = vectors(x)
        return np.column_stack([q, b, a, u, b - q, u - q, x[:, [18, 26]]])

    current = relation(now)
    # Suppress the velocity spike caused by a single rounded pose.
    lag = (current - relation(three)) / 0.1
    recent = (current - relation(one)) * 30
    cols = [
        p,
        blade,
        body,
        tip,
        z,
        pv / 8,
        speed / 8,
        rival / 8,
        wrist / 8,
        (pv - speed) / 8,
        (pv - wrist) / 10,
        (rival - speed) / 8,
        (wrist - speed) / 8,
        lag.clip(-20, 20) / 8,
        recent.clip(-20, 20) / 10,
    ]
    for gap in (
        blade - p,
        tip - p,
        rival * 0.1 + tip - p,
        body - p,
        blade - tip,
        blade - p + (wrist - pv) * 0.08,
        body - p + (rival - pv) * 0.22,
    ):
        r = length(gap)
        cols.extend([gap, r, np.exp(-1.5 * r)])
    return np.column_stack(cols).clip(-7, 7).astype("f")


def sample(game):
    """For each side, use the nearest skater and the closest eligible opposition."""
    b = game.body
    p = game.puck
    step = np.arange(len(b))
    starts = np.repeat(np.arange(len(game.start) - 1), np.diff(game.start))
    legal = (step >= game.start[starts] + PAST + DELAY) & (step + max(FUTURE) < game.start[starts + 1])
    body_distance = length(b[:, :, :2] - p[:, None, [0, 2]])
    blade = length(b[:, :, 7:10] - p[:, None, :3])
    fast = length(b[:, :, 2:4])
    gap = length(b[:, :, 10:13] - p[:, None, 3:6])
    near = (blade < 0.85) & (gap < 9.0) & (game.flag[:, :, 3] == 0)
    dirs = body_distance + 0.95 * blade
    dirs[:, [4, 9]] = np.inf
    for side in [0, 5]:
        slot = side + dirs[:, side : side + 4].argmin(1)
        other = 5 - side + dirs[:, 5 - side : 9 - side].argmin(1)
        delay = np.maximum(0, step - DELAY)
        lagged_body = b[delay, 5 - side : 9 - side, :2] - b[step, slot, :2][:, None, :]
        nearest = 5 - side + length(lagged_body).argmin(1)
        reach = blade[step, slot]
        away = blade[step, other]
        occupied = near[step, slot] | near[step, other]
        theirs = body_distance[step, other]
        # Avoid credit for another player winning the battle on a different stick.
        outsiders = blade.copy()
        outsiders[step, slot] = np.inf
        outsiders[step, other] = np.inf
        viable = (
            legal
            & occupied
            & (nearest == other)
            & (p[:, 1] < 0.42)
            & (reach < 2.7)
            & (away < 2.7)
            & (body_distance[step, slot] < LIMIT)
            & (theirs < 4.6)
            & (game.flag[step, slot, 3] == 0)
            & (game.flag[step, other, 3] == 0)
            & (outsiders.min(1) > 1.0)
            & (fast[step, slot] < 15)
            & (fast[step, other] < 15)
        )
        t = np.flatnonzero(viable)
        if not len(t):
            continue
        i, j = slot[t], other[t]
        h = game.hand[starts[t], i]
        if not np.all(abs(h) == 1):
            raise ValueError("Hands must be explicit")

        def obs(k):
            return local(h, b[t + k, i], p[t + k], b[t + k - DELAY, j])

        o = obs(0)
        one, three = obs(-1), obs(-3)
        future = np.stack([obs(k) for k in FUTURE], 1)
        target = path(o, future)
        f = t[:, None] + np.arange(1, max(FUTURE) + 1)
        # Quality weights are based on geometry, never claimed as official custody.
        us = near[f, i[:, None]]
        them = near[f, j[:, None]]
        moving = fast[f, i[:, None]] > 3.5
        clear = outsiders[f].min(2) > 1.0
        recovery = (us & ~them & clear & moving).mean(1)
        threat = (them & ~us & clear).mean(1)
        withdrew = ((~them) & clear).all(1)
        role = 1 + (reach[t] > away[t]).astype(int)
        weight = (0.42 + 1.65 * recovery + 0.38 * withdrew * (role == 2) + 0.35 * (1.0 - threat)).astype(
            "f"
        )
        ok = (clear.sum(1) >= 5) & (np.abs(target).max((1, 2)) < 4.2) & (o[:, 82] < 6.5)
        # The live encoder also has a history. Ensure no hidden identifier
        # or exact touch label can enter the model.
        yield dict(
            x=inputs(o, one, three)[ok],
            target=target[ok],
            role=role[ok],
            g=np.full(ok.sum(), int(game.id[1:]), int),
            weight=weight[ok],
            balance=np.column_stack([recovery, threat])[ok].astype("f"),
            r=pos(o)[ok],
            recent=path(three, o[:, None])[:, 0][ok],
        )


def gather(a):
    replays.ARRAYS = a.arrays
    blocks = []
    for n in pool.GROUPS["learn"]:
        name = f"G{n:03d}"
        if not (a.arrays / (name + ".npz")).is_file():
            raise FileNotFoundError(name)
        game = replays.load(name)
        if str(game.build) != "1572":
            raise ValueError("Expected the training build")
        rows = list(sample(game))
        blocks.extend(rows)
        print(name, sum(len(z["x"]) for z in rows), flush=True)
    values = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if any(not np.isfinite(x).all() for x in values.values()):
        raise ValueError("Nonfinite examples")
    y = values["target"]
    print(
        len(y), np.unique(values["role"], return_counts=True), np.median(length(y), axis=0), flush=True
    )
    cfg = dict(past=PAST, future=FUTURE, delay=DELAY)
    with a.out.open("xb") as f:
        np.savez_compressed(f, settings=np.frombuffer(json.dumps(cfg).encode(), "u1"), **values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("out", type=Path)
    gather(p.parse_args())
