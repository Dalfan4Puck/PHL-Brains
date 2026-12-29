from __future__ import annotations

import numpy as np

from phl_brains.ctu.roster.data import (
    blade,
    board,
    body_axes,
    flat,
    length,
    rot,
    vector,
)

NET = 40.25924


def pair(t):
    return np.ascontiguousarray(t, dtype="f")


def panel(*a):
    return np.concatenate([v[..., None] if v.ndim == a[0].ndim - 1 else v for v in a], axis=-1).astype("f")


def near(p):
    d = length(p)
    return panel(p / np.maximum(0.18, d)[..., None], d / (d + 6.0))


def meet(p, dv):
    t = np.clip(-(p * dv).sum(-1) / np.maximum(0.24, (dv * dv).sum(-1)), 0.0, 1.5)
    offset = p + t[..., None] * dv
    return panel(offset / 3.0, t, length(offset) / 3.0)


def situation(f, b, s):
    right, front = body_axes(b)
    side = b[:, 0]
    hand = b[:, 1]

    def own(v):
        return vector(v, right, front)

    center = flat(b[:, 4:7])
    v = own(flat(b[:, 11:14]))
    yaw = b[:, 15] * hand
    controls = panel(np.c_[hand * b[:, 36], b[:, 37]], b[:, 19], b[:, 20], b[:, 21])
    tip, tv = blade(b)
    blade_pos = own(flat(tip) - center)
    blade_speed = own(flat(tv))
    axis = own(flat(rot(b[:, 25:29], [0.0, 0.0, 1.0])))
    pk = f[:, 4:7]
    pv = own(flat(f[:, 7:10]))
    puck = own(flat(pk) - center)
    point = puck - blade_pos
    pose = panel(blade_pos / 2.0, tip[:, 1] * 2.0, hand * b[:, 35] * 0.25)
    spin = own(flat(b[:, 32:35])) * hand[:, None]
    hands = panel(
        pose, (blade_speed - v) / 10.0, tv[:, 1] / 10.0, axis, spin / 10.0, hand * b[:, 33] / 10.0
    )
    jet = panel(
        puck / 2.0,
        near(puck),
        pk[:, 1] * 2.0,
        pv / 8.0,
        (pv - v) / 5.0,
        f[:, 8] / 7.0,
        point / 0.7,
        (blade_speed - pv) / 10.0,
        meet(puck, pv - v),
    )
    node = np.stack([side * hand * np.ones(len(b)), side], 1)
    rink = center * node
    attack = own(np.stack([np.zeros_like(side), side], 1))
    attack_net = own(np.stack([-center[:, 0], side * NET - center[:, 1]], 1))
    home_net = own(np.stack([-center[:, 0], -side * NET - center[:, 1]], 1))
    twin = np.where((rink[:, 1] >= 0.0)[:, None], attack_net, home_net)
    clear, normal = board(center)
    space, pnormal = board(flat(pk))
    direction = own(normal)
    inward = (v * direction).sum(1)
    along = v[:, 0] * direction[:, 1] - v[:, 1] * direction[:, 0]
    crease = panel(
        near(attack_net),
        near(home_net),
        near(attack_net - puck),
        attack,
        attack_net / 8.0,
        twin / 5.0,
        meet(twin, -v),
    )
    wall = panel(
        direction,
        clear / 6.0,
        inward / 8.0,
        along / 8.0,
        (clear - inward * 0.9) / 4.0,
        space / 5.0,
        own(pnormal),
        (pv * own(pnormal)).sum(1) / 10.0,
    )
    motion = panel(v / 8.0, yaw / 3.0, b[:, 17], b[:, 3], controls, rink / np.array([22.0, 46.0], "f"))

    def other(vv):
        return vector(vv, right[:, None, :], front[:, None, :])

    pos = other(flat(s[:, :, 4:7]) - center[:, None])
    velocity = other(flat(s[:, :, 11:14]))
    orientation = other(flat(rot(s[:, :, 7:11], [0.0, 0.0, 1.0])))
    stick, ds = blade(s)
    end = other(flat(stick) - center[:, None])
    sv = other(flat(ds))
    relative = end - puck[:, None]
    ally = s[:, :, 0] == side[:, None]
    player = s[:, :, 0] != 0
    goalie = s[:, :, 2] > 0.5
    enemy = ~ally & player & ~goalie
    partner = ally & player & ~goalie
    diff = velocity - v[:, None]
    gap = length(pos)
    objects = panel(
        near(pos),
        pos / 5.0,
        velocity / 8.0,
        orientation,
        near(relative),
        relative / 2.0,
        (end - pos) / 2.0,
        stick[:, :, 1] * 2.0,
        (sv - velocity) / 12.0,
        (sv - pv[:, None]) / 12.0,
        s[:, :, 3],
        s[:, :, 20],
        ally,
        goalie,
        meet(pos + 0.1 * velocity, diff),
        s[:, :, 42] + s[:, :, 43],
        player,
    )
    objects[~player] = 0.0

    def closest(mask, r):
        d = np.where(mask, r, np.inf)
        j = d.argmin(1)
        idx = np.arange(len(j))
        ok = np.isfinite(d[idx, j])

        def grab(x):
            out = x[idx, j]
            return np.where(ok.reshape((len(ok),) + (1,) * (x.ndim - 2)), out, 0.0)

        return grab

    marker = closest(enemy, gap)
    poke = closest(enemy, length(relative))
    mate = closest(partner, gap)
    keeper = closest(player & goalie & ~ally, gap)
    closest_skates = marker(pos)
    fast = marker(velocity)
    blade_at = poke(relative)
    body = panel(
        near(closest_skates),
        closest_skates / 4.0,
        fast / 8.0,
        marker(orientation),
        meet(closest_skates + 0.1 * fast, fast - v),
        marker(end) / 3.0,
    )
    stickspace = panel(near(blade_at), blade_at / 2.0, (poke(sv) - pv) / 12.0, mate(pos) / 6.0)
    keeper_a = keeper(pos)
    goalmouth = panel(
        (keeper_a - attack_net) / 2.0,
        keeper(velocity) / 5.0,
        keeper_a / 5.0,
        meet(keeper_a + 0.1 * keeper(velocity), keeper(velocity) - v),
        keeper(s[:, :, 20]),
        keeper(s[:, :, 42] + s[:, :, 43]),
    )
    x = panel(motion, hands, jet, crease, wall, body, stickspace, goalmouth)
    if not np.isfinite(x).all() or not np.isfinite(objects).all():
        raise ValueError("Incomplete sensory record")
    return (pair(np.clip(x, -3.0, 3.0)), pair(np.clip(objects, -3.0, 3.0)), pose, controls)
