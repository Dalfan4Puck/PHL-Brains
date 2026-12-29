from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.races as races
from phl_brains.ctu.roster.data import board, body_axes, flat, length

NET = 40.25924

TIMES = np.array([0.4000000059604645, 0.800000011920929, 1.2000000476837158], dtype="<f4")


def lut(a, i):
    return a[np.arange(len(i)), i]


def piece(a, age):
    m = a.shape
    dense = races.process(a.reshape(-1, 3, 2), age + 0.1)
    return dense.reshape(m[0], 10, 3, 2).transpose(0, 2, 1, 3)


def positions(s, est, age):
    team = s[..., 0, None, None]
    dt = age[None, :, None, None] + 0.1
    motion = piece(est[..., :2] * 8.0 * team, age)
    body = s[:, None, :, 3:5] + dt * motion
    raw = piece(est[..., 4:6] * team * 2.3, age)
    stick = body + 0.86 * raw + 0.14 * (s[:, None, :, 9:11] - s[:, None, :, 3:5])
    p = s[:, 0, 14:17:2]
    v = s[:, 0, 17:20:2]
    valid = (s[:, :, 0] != 0) & (s[:, :, 2] == 0)
    d = length(s[:, :, 9:11] + 0.1 * s[:, :, 5:7] - p[:, None])
    weights = np.where(valid, np.exp(-1.32 * d.clip(max=25)), 0.0)
    total = weights.sum(-1)
    mean = (weights[:, None, :, None] * stick).sum(2) / total[:, None, None].clip(1e-06)
    price = (length(v) - 12.0).clip(0.0)
    keep = (total / (total + 0.21) * np.exp(-0.3 * price)).clip(0.0, 0.89)
    flight = p[:, None] + v[:, None] * ((1.0 - np.exp(-0.3 * age)) / 0.3)[None, :, None]
    projected = flight + (mean - flight) * keep[:, None, None]
    return (body, stick, projected, weights, valid)


def normalize(d):
    return d / length(d).clip(0.05)[..., None]


def environment(s, actors, q, pose, tip, puck):
    """Geometry shared by prediction and supervision at each of three times."""
    side = lut(s, actors)[:, 0]
    keep = s[:, :, 2] == 1
    friends = (s[:, :, 0] == side[:, None]) & ~keep & (actors[:, None] != np.arange(10))
    opponents = (s[:, :, 0] == -side[:, None]) & ~keep
    ours = friends[:, None, None]
    rival = opponents[:, None, None]
    who = side[:, None, None]
    body = pose[:, None]
    sticks = tip[:, None]
    a = q[..., :2]
    look = q[..., 2:4]
    p = puck[:, None]
    ray = a - p
    rel = a[:, :, :, None] - body
    dc = length(rel)
    dist = length(ray)
    attack = who * a[..., 1]
    lead = ray[..., 1] * who
    width = np.abs(a[..., 0])
    goal = np.zeros_like(p)
    goal[..., 1] = -NET * who
    focus = goal - p
    goalway = goal - a
    facing = (normalize(-ray) * look).sum(-1)

    def closest(mask, d=dc):
        return np.where(mask, d, 80.0).min(-1)

    def opening(x):
        r = x - p[..., None, :]
        t = ((r * ray[..., None, :]).sum(-1) / (dist[..., None] ** 2).clip(0.09)).clip(0.0, 1.0)
        return closest(rival, length(r - t[..., None] * ray[..., None, :]))

    lane = np.minimum(opening(body) / 1.15, opening(sticks) / 0.73)
    projected = (focus * ray).sum(-1) / (focus**2).sum(-1).clip(0.25)
    inside = length(ray - projected.clip(0.0, 1.0)[..., None] * focus)
    press = length(body - p[..., None, :])
    alt = closest(ours, press)
    room = closest(rival)
    teammate = closest(ours)
    blade = closest(rival, length(a[..., None, :] - sticks))
    depot = (body[..., 1] * who[..., None] < 7.0) & (np.abs(body[..., 0]) < 11.0) & (press > 2.8)
    guard = rel[..., 1] * who[..., None]
    cover = closest(rival & depot, dc + np.maximum(0.0, guard - 0.5))
    mark = closest(rival & depot, dc)
    forward = closest(rival & ((body[..., 1] - a[..., None, 1]) * who[..., None] > 0.0))
    deep = (body[..., 1] - p[..., None, 1]) * who[..., None]
    help_ = ((deep < -0.5) & ours & (np.abs(body[..., 0]) < 12.0)).sum(-1)
    partner = (ours & (press < 4.0)).sum(-1)
    split = closest(ours & (deep > 1.0), press)
    return (
        side,
        friends,
        opponents,
        ray,
        dist,
        lead,
        attack,
        width,
        facing,
        goalway,
        lane,
        projected,
        inside,
        alt,
        room,
        teammate,
        blade,
        cover,
        mark,
        forward,
        help_,
        partner,
        split,
    )


def features(s, actors, own, estimate, route, delay=0.0):
    time = TIMES + np.float32(delay)
    b, tips, p, w, active = positions(s, estimate, time)
    (
        side,
        mates,
        rivals,
        ray,
        dist,
        lead,
        attack,
        width,
        see,
        goalway,
        lane,
        proj,
        inside,
        alt,
        room,
        team,
        stick,
        cover,
        mark,
        forward,
        help_,
        partner,
        split,
    ) = environment(s, actors, route, b, tips, p)
    location = route[..., :2]
    face = route[..., 2:4]
    n = len(actors)
    valid = lut(s, actors)
    current = flat(own[:, 4:7])
    velocity = flat(own[:, 11:14])
    direction = body_axes(own)[1]
    travel = location - current[:, None, None]
    nose = normalize(-ray)
    lengthwise = normalize(travel)
    public = lut(b.transpose(0, 2, 1, 3), actors)
    r = side[:, None, None]
    near = lut(s, actors)[:, 14:17:2]
    d = near - current
    team_distance = team
    team = w * mates
    other = w * rivals
    norm = w.sum(1) + 0.21
    gap = length(s[:, :, 3:5] - near[:, None])
    close = np.where(mates, gap, 80.0).min(-1)
    facing = np.stack((direction[:, 1], -direction[:, 0]), -1)
    speed = length(velocity)
    nearest = np.where(rivals, gap, 80.0).min(-1)
    y = lut(estimate, actors)
    context = np.column_stack(
        [
            current * side[:, None] / [22.0, 46.0],
            velocity * side[:, None] / 9.0,
            direction * side[:, None],
            own[:, 15] / 3.0,
            own[:, 17],
            own[:, [36, 37, 19, 20, 21]],
            valid[:, 13] - 1.0,
            near * side[:, None] / [22.0, 46.0],
            d * side[:, None] / 20.0,
            valid[:, 17:20:2] * side[:, None] / 15.0,
            length(d) / 20.0,
            speed / 8.0,
            close / 14.0,
            nearest / 14.0,
            (team.sum(1) - other.sum(1)) / norm,
            (team.sum(1) + other.sum(1)) / norm,
            w[np.arange(n), actors] / norm,
            mates.sum(1) / 3.0,
            rivals.sum(1) / 4.0,
            y[:, 1, 6:10],
            y[:, :, :2].reshape(n, -1),
            (normalize(d) * direction).sum(-1),
            (velocity * facing).sum(-1) / 5.0,
        ]
    )
    q = public[:, None] - location
    wall, normal = board(location.reshape(-1, 2))
    distance = wall.reshape(location.shape[:-1])
    align = (lengthwise * face).sum(-1)

    def vprod(x, y):
        return (x * y).sum(-1)

    def col(*xs):
        return np.stack(np.broadcast_arrays(*xs), -1)

    local = col(
        travel[..., 0] * r / 7.0,
        travel[..., 1] * r / 7.0,
        face[..., 0] * r,
        face[..., 1] * r,
        align,
        length(travel) / 8.0,
        vprod(lengthwise, nose),
        see,
        dist / 20.0,
        lead / 16.0,
        nose[..., 0] * r,
        nose[..., 1] * r,
        attack / 40.0,
        width / 18.0,
        lane / 3.0,
        1.0 / (1.0 + lane),
        room / 8.0,
        team_distance / 7.0,
        stick / 6.0,
        alt / 10.0,
        cover / 7.0,
        mark / 9.0,
        forward / 10.0,
        proj,
        inside / 6.0,
        help_ / 2.0,
        partner / 2.0,
        split / 12.0,
        q[..., 0] * r / 4.0,
        q[..., 1] * r / 4.0,
        distance / 6.0,
        1.0 / (1.0 + np.maximum(distance, 0.0)),
        length(goalway) / 30.0,
        (NET - attack) / 32.0,
        (dist - alt) / 9.0,
        (location[..., 0] - near[:, None, None, 0]) * r / 25.0,
        vprod(face, direction[:, None, None]),
    )
    return (context.astype("f").clip(-4.0, 4.0), local.astype("f").clip(-4.0, 4.0))
