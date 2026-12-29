from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import phl_brains.ctu.roster.team.serve as serve
from phl_brains.ctu.roster.data import blade, board, body_axes, flat, length

NET = 40.25924


@dataclass
class Menu:
    state: np.ndarray
    options: list
    moves: np.ndarray


def pick(value, velocity, actions, limit=6):
    """Distinct wrist motions per receiver, highest model fit first."""
    best = value.max(-1)
    ti = value.argmax(-1)
    order = np.argsort(-best, axis=1, kind="stable")
    rows = []
    for j, ids in enumerate(order):
        keep = []
        for a in ids:
            if best[j, a] < 0.002 or len(keep) >= limit:
                break
            if keep:
                dv = length(velocity[keep] - velocity[a])
                wrist = np.mean(np.abs(actions[keep, :, 6:8] - actions[a, :, 6:8]), axis=(1, 2))
                if ((dv < 1.3) & (wrist < 7.0)).any():
                    continue
            rows.append((j, int(a), int(ti[j, a])))
            keep.append(int(a))
    return sorted(rows, key=lambda row: -value[row])


def defence(s, y, i, path, when):
    """Clearance to the opposing sticks and bodies over a predicted flight."""
    ids = np.flatnonzero(s[:, 0] == -s[i, 0])
    fraction = np.linspace(0.11, 1.0, 7, dtype="f")
    t = when[:, None] * fraction
    future, stick = serve.Passing.destinations(y, ids)
    offset = (t - serve.TIMES[0]) / (serve.TIMES[1] - serve.TIMES[0]) + 1.0
    scale = 1.0 - np.minimum(1.0, t / serve.TIMES[0])
    ix = offset.astype(int).clip(1, len(serve.TIMES) - 1)
    f = (offset - ix).clip(0.0, 1.0)[None, :, :, None]

    def forecast(v, last):
        base = (1.0 - f) * v[:, ix - 1] + f * v[:, ix]
        w = scale[None, :, :, None]
        return (1 - w) * base + w * s[ids, None, None, last : last + 2]

    bodies = forecast(future, 3)
    tips = forecast(stick, 9)
    start = s[i, 14:17:2]
    line = start + (path[:, None] - start) * fraction[None, :, None]
    d = length(bodies - line[None]).min(0)
    g = length(tips - line[None]).min(0)
    dist = board(line.reshape(-1, 2))[0].reshape(line.shape[:2])
    return np.stack([d.min(-1), g.min(-1), d[:, -1], g[:, -1], dist.min(-1)], 1).clip(-3.0, 9.0)


def evaluate(planner, frame, y, i, u, limit=6):
    z = planner.consider(frame, y, i, u, ranked=True)
    if z is None:
        return None
    rows = pick(z["value"], z["velocity"], z["actions"], limit)
    if not rows:
        return None
    s = y["s"]
    side = s[i, 0]
    js = z["js"]
    point = flat(frame.f[4:7])
    g = frame.b[i]
    stick, vel = blade(g)
    right, front = body_axes(g)
    puck_speed = flat(frame.f[7:10])
    depth = NET - point[1] * side
    goal = np.array([0.0, side * NET], "f")
    opposition = s[:, 0] == -side
    signs = opposition & (s[:, 2] == 0)
    keeper = opposition & (s[:, 2] == 1)
    body = s[signs, 3:5]
    stick_away = s[signs, 9:11]
    speed = s[signs, 5:7]
    watch = np.minimum(length(body - point), length(stick_away - point))
    closing = length(body - point + 0.4 * (speed - flat(g[11:14])))
    danger = float(watch.min())
    first = float(closing.min())
    passlane = y["room"][js]
    options = int(len(js))
    freedom = board(point[None])[0][0]
    distance = length(goal - point)
    central = np.exp(-0.5 * (point[0] / 6.0) ** 2)
    direct = np.dot(front, goal - point) / max(0.5, distance)
    state = np.array(
        [
            depth / 35,
            distance / 40,
            central,
            direct,
            abs(point[0]) / 18,
            min(14.0, freedom) / 8.0,
            options / 3,
            signs.sum() / 4,
            keeper.any(),
            s[i, 13] - 1,
            g[17],
            g[15] / 3.0,
            length(flat(g[11:14])) / 10.0,
            side * g[13] / 9.0,
            frame.f[5],
            length(stick - frame.f[4:7]),
            length(frame.f[7:10] - g[11:14]) / 10.0,
            length(puck_speed) / 12.0,
            side * puck_speed[1] / 12.0,
            np.dot(flat(stick) - point, right),
            np.dot(flat(stick) - point, front),
            np.dot(flat(vel) - puck_speed, front) / 8.0,
            np.minimum(danger, 10.0) / 4.0,
            np.minimum(first, 10.0) / 5.0,
            1.0 / (1.0 + danger),
            (watch < 3.0).sum() / 2.0,
            ((body[:, 1] - point[1]) * side > 0).sum() / 3.0,
            np.minimum(10.0, np.minimum(passlane[:, 2], passlane[:, 3]).max()) / 6.0,
            y["soon"][i, 1] * 3,
            y["soon"][i, 2] * 3,
            y["zone"][i, 2],
            y["recipient"][i, js].max(),
        ],
        "f",
    )
    j, a, t = np.array(rows, dtype=int).T
    r = js[j]
    catch = z["tail"][a, t]
    flight = serve.TIMES[t]
    delta = catch - point
    v = z["velocity"][a]
    away = length(delta)
    pressure = defence(s, y, i, catch, flight)
    fit = z["quality"][a]
    drift = length(catch - z["body"][j, t])
    offset = length(catch - z["stick"][j, t])
    uncertainty = z["spread"][a]
    error = length(uncertainty * delta[:, ::-1]) / away.clip(0.3)
    approach = length(s[r, 5:7] - v)
    face = s[r, 7:9]
    score = z["value"][j, a, t]
    actions = z["actions"][a]
    state2 = np.column_stack(
        [
            score * 4.0,
            fit[:, 0],
            fit[:, 1],
            fit[:, 3],
            error / 6.0,
            length(uncertainty) / 9.0,
            length(v) / 18.0,
            flight / 1.4,
            away / 16.0,
            drift / 2.0,
            offset / 2.0,
            z["gap"][j, a, t] / 2.0,
            delta[:, 1] * side / 12.0,
            (distance - length(catch - goal)) / 12.0,
            np.abs(catch[:, 0]) / 18.0,
            length(catch - goal) / 32.0,
            s[r, 13] - 1,
            y["recipient"][i, r],
            y["retain"][i, r],
            y["zone"][r, 2],
            length(s[r, 5:7]) / 9.0,
            approach / 15.0,
            (face * v).sum(-1) / 17.0,
            np.minimum(y["room"][r, 0], y["room"][r, 1]).clip(0, 10) / 6.0,
            np.minimum(y["room"][r, 2], y["room"][r, 3]).clip(0, 10) / 6.0,
            pressure / 5.0,
            (front * v).sum(-1) / 16.0,
            (right * v).sum(-1) / 16.0,
            np.abs(np.diff(actions[:, :, 7], axis=1)).sum(1) / 90.0,
            fit[:, 4] - fit[:, 5],
        ]
    ).astype("f")
    opts = [
        serve.Option(int(i), int(dest), float(sc), float(q), float(tm), control, loc)
        for dest, sc, q, tm, control, loc in zip(r, score, fit[:, 3], flight, actions, catch)
    ]
    if not (np.isfinite(state).all() and np.isfinite(state2).all()):
        raise ValueError("Invalid pass comparison")
    return Menu(state.clip(-4, 4), opts, state2.clip(-4, 4))
