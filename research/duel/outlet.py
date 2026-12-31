"""Learning to carry through a challenge from a reacting defender.

The targets know what happened at 100 Hz. The choices only see the
ordinary delayed view and the player's skating forecast at 30 Hz.
"""

import numpy as np
import torch
from phl_brains.ctu import geometry as g, score
from research.mentor.outcomes import stretches
from . import mind, review, stride


FIELDS = (
    "held escape lost taken kept back touched own them lastOwn lastThem "
    "moving skating pushed pressureMoves progress shot goal stable attack "
    "crowded wall stalled front duration under reached"
).split()


def labels(own, tight, fast, pinned):
    """Continuous holds, measured after the practice decision."""
    long = 0
    free = ~tight & fast & ~pinned
    escape = False
    for a, z in review.bursts(own):
        long = max(long, z - a)
        if z - a < 50:
            continue
        pressure = np.flatnonzero(tight[a:z])
        if len(pressure):
            t = a + pressure[0]
            if z - t >= 50 and stretches(free[t:z], 25).any():
                escape = True
    return long, escape


def outcome(frames, raw, start, side):
    b, h = score.samples(frames, raw)
    i, j = side, 5 - side
    sign = 1 if i == 0 else -1
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    mine, other = owner == i, owner == j
    pulse = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
    block = (h[:, :, 6:8] > 0).any((1, 2))
    blade = g.blade(b[:, j])[0]
    tip = g.length(blade - puck[:, :3])
    me, rival = (g.flat(b[:, k, 4:7]) for k in (i, j))
    net = np.array([0, sign * g.NET])
    line = net - g.flat(puck[:, :3])
    depth = g.length(line)
    speed = (g.flat(puck[:, 3:]) * line).sum(1) / depth.clip(0.1)
    axis = g.unit(net - me)
    front = ((me - rival) * axis).sum(1) > 0.65
    loss = [
        x
        for x in review.disruptions(mine, other, pulse[:, j], block, depth, speed, front)
        if x["tick"] >= start
    ]
    dist = g.length(me - rival)
    tight = (tip <= 1.25) | (dist < 3)
    v = g.flat(b[:, i, 11:14])
    pace = g.length(v)
    moving = pace >= 4
    touch = pulse[:, i] & mine
    pin = stretches(touch, 50)
    carry = mine & moving
    skating = carry & ~pin
    late = slice(max(start, len(puck) - 30), None)
    long, escape = labels(*(x[start:] for x in (mine, tight, moving, pin)))
    # Don't mistake launching the puck out of reach for advancing with it.
    flow = np.clip((v * axis).sum(1), -12, 12)
    progress = (flow * mine)[start:].sum() * 0.01
    kept = len(mine) - start >= 50 and mine[start : start + 50].all()
    # A short diagnostic for a driven release on a line toward goal.
    # The scored matches continue to use the league shot counter.
    flight = (speed > 9) & (depth < 25) & ~mine & ~other
    fly = np.flatnonzero(flight[start:])
    drove = any(touch[max(start, start + t - 14) : start + t].any() for t in fly)

    def mean(x):
        return x[start:].mean()

    return np.array(
        [
            long >= 50,
            escape,
            bool(loss),
            any(x["held"] for x in loss),
            kept,
            mean(touch & (h[:, i, 4] > 0) & (h[:, i, 5] < 0.5)),
            touch[start:].any(),
            mean(mine),
            mean(other),
            mine[late].mean(),
            other[late].mean(),
            mean(carry),
            mean(skating),
            mean(carry & pin),
            mean(skating & tight),
            progress,
            drove,
            raw[-1, 11] * sign,
            min(1, long / 90),
            mean(skating & (flow > 1.5)),
            mean((dist < 1.4) & (pace < 1.5)),
            mean(g.board(me)[0] < 0.62),
            mean(pace < 1),
            front[max(0, start - 1)],
            len(puck) - start,
            mean(mine & tight),
            mean(tip < 0.65),
        ],
        dtype="f",
    )


def utility(scores):
    d = {k: scores[..., i] for i, k in enumerate(FIELDS)}
    return (
        1.25 * d["escape"]
        + 0.60 * d["held"]
        + 0.32 * d["kept"]
        + 0.32 * d["stable"]
        + 1.65 * d["own"]
        + 0.45 * d["lastOwn"]
        + 0.94 * d["skating"]
        + 0.48 * d["attack"]
        + 0.27 * d["pressureMoves"]
        - 0.35 * d["pushed"]
        + 0.60 * np.clip(d["progress"] / 5, -1, 1)
        - 0.65 * d["lost"]
        - 0.65 * d["taken"]
        - 0.8 * d["them"]
        - 0.24 * d["lastThem"]
        - 0.46 * d["crowded"]
        - 0.33 * d["stalled"]
        - 0.22 * d["wall"]
        + 0.32 * d["shot"]
        + 4 * d["goal"]
    )


def geometry(x, q):
    """Compare each projected turn to the challenger and to its delayed blade.

    Use the visible blade motion relative to the puck with a short decay.
    The rival's response is unknown. Only the rollout labels have it.
    """
    scene = x[:, 69:]

    def p(k):
        return scene[:, None, k : k + 2]

    shifts = q[..., 11:13]
    ours, puck, body, tip, rival = (p(i) for i in (32, 34, 42, 44, 46))
    # Scene stores the change of (challenger blade - puck) in reverse.
    # Blend it out as the forecast approaches half a second.
    past = (-10 * p(60)).clamp(-12, 12)
    ahead = []

    def size(a):
        return torch.linalg.vector_norm(a, dim=-1, keepdim=True)

    for j in (0, 1, 2, 3):
        t = mind.HORIZONS[j] / 30
        scale = t / stride.SECONDS
        delta = shifts * (min(1, scale) ** 2 + 1.5 * max(0, scale - 1))
        predicted = p(81 + 12 * j)
        origin = body + (rival - ours) * t
        blade = tip + (rival - ours) * t
        direct = tip - puck + past * min(t, 0.18)
        gap = 0.5 * direct + 0.5 * (blade - predicted)
        # Forecast the separation between the other blade and a puck
        # staying within reach, from coasting to moving with the skater.
        carried = predicted + delta * 0.65
        stick = gap - delta * 0.65
        target = carried - origin
        ray = (stick.square().sum(-1, keepdim=True)).clamp_min(0.05)
        u = ((delta - carried) * stick).sum(-1, keepdim=True) / ray
        shield = size(delta - carried - u.clamp(0, 1) * stick)
        line = ((carried - delta) * (origin - delta)).sum(-1, keepdim=True)
        same = line / (size(carried - delta) * size(origin - delta)).clamp_min(0.05)
        drive = (delta * p(27)).sum(-1, keepdim=True)
        current = torch.cat(
            [
                stick,
                size(stick),
                torch.exp(-size(stick)),
                target,
                size(target),
                shield,
                u.clamp(-2, 2),
                same,
                drive,
            ],
            -1,
        ).clamp(-7, 7)
        ahead.extend((current, (current - current[:, :1]).clamp(-3, 3)))
    return torch.cat([q, *ahead], -1)
