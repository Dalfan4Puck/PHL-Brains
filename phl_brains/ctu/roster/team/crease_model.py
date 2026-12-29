from __future__ import annotations

import numpy as np

from phl_brains.ctu.roster.data import body_axes, flat

IN_SCALE = np.array(
    [0.41999998688697815, 0.20999999344348907, 0.6299999952316284, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    dtype="<f4",
)

SCALE = np.array(
    [
        0.4099999964237213,
        0.5199999809265137,
        0.6200000047683716,
        0.20100000500679016,
        0.08100000023841858,
        0.06700000166893005,
        0.004000000189989805,
    ],
    dtype="<f4",
)


def axes(angle):
    return np.stack([np.sin(angle), np.cos(angle)], -1)


def local(x, yaw):
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.stack((x[..., 0] * c - x[..., 1] * s, x[..., 0] * s + x[..., 1] * c), -1)


def world(x, yaw):
    return local(x, -yaw)


def start(b, lateral):
    front = body_axes(b)[1]
    yaw = np.arctan2(front[..., 0], front[..., 1])
    v = local(flat(b[..., 11:14]), yaw)
    x = np.concatenate(
        [v, b[..., [15]], lateral[..., None], b[..., 17:18], b[..., 19:22], b[..., 36:38]], -1
    )
    return (flat(b[..., 4:7]).astype("f"), yaw.astype("f"), x.astype("f"))


def features(x, u):
    return np.concatenate((x * IN_SCALE, u), axis=-1).astype("f")


def apply(net, x):
    for i, (w, b) in enumerate(net):
        x = x @ w + b
        if i != len(net) - 1:
            x /= 1.0 + np.exp(np.clip(-x, -34, 34))
    return x


def step(net, at, angle, x, u):
    pred = apply(net, features(x, u)) * SCALE
    yaw = (x[:, 2] + pred[:, 2]).clip(-3.7, 3.7)
    vy = x[:, :2] + pred[:, :2]
    position = at + 0.1 * world(0.45 * x[:, :2] + 0.55 * vy + pred[:, 4:6], angle)
    delta = 0.045 * x[:, 2] + 0.055 * yaw + pred[:, 6]
    vel = local(vy, delta).clip(-6.55, 6.55)
    side = (x[:, 3] + pred[:, 3]).clip(-1.0, 1.0)
    slide = u[:, 3]
    run = (u[:, 2] > 0.5) & (slide < 0.5) & (x[:, 4] > np.where(x[:, 5] > 0.5, 0.01, 0.25))
    energy = (x[:, 4] + np.where(run, -0.1 / 1.4, np.where(slide > 0.5, 0.1 / 12, 0.1 / 8))).clip(0.0, 1.0)
    update = np.column_stack((vel, yaw, side, energy, run, slide, u[:, 4], u[:, :2])).astype("f")
    return (position, angle + delta, update)


def simulate(model, b, lateral, actions):
    at, angle, x = start(b, lateral)
    if actions.ndim != 3 or actions.shape[0] != len(b) or actions.shape[2] != 6:
        raise ValueError("Expected one sequence per goalie pose")
    history = []
    for u in actions.swapaxes(0, 1):
        at, angle, x = step(model, at, angle, x, u)
        history.append(np.column_stack([at, angle, world(x[:, :2], angle), x[:, 2:5]]))
    return np.stack(history, 1)
