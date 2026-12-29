from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.crease_model as skate
from phl_brains.ctu.roster.data import flat, length

AT = (0, 12, 27, 45)

FLIP = np.array(
    [
        -1.0,
        1.0,
        -1.0,
        1.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
        1.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
        1.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,
        1.0,
        1.0,
    ],
    dtype="<f4",
)

NET = 40.25924

PAST = (0, 6, 14)

SIGN = np.array([-1.0, 1.0, -1.0, 1.0], dtype="<f4")


def relative(pos, s):
    return flat(pos) * np.asarray(s)[..., None] + np.array([0.0, NET], "f")


def features(tape, side):
    s = np.asarray(side, dtype="f")[..., None]
    h = relative(tape[..., 4:7], s)
    width = np.sqrt((h * h).sum(-1, keepdims=True) + 2.0)
    vel = flat(tape[..., 7:10]) * s[..., None]
    parts = (
        h / np.array([12.0, 36.0], "f"),
        h / width,
        8.0 / (width + 4.0),
        vel / 14.0,
        h / np.maximum(4, h[..., 1:2] + 4),
        tape[..., 5:6],
        tape[..., 8:9] * 0.2,
    )
    x = np.concatenate(parts, -1).clip(-2.75, 2.75)
    return x.reshape(*x.shape[:-2], len(FLIP)).astype("f")


def predict(net, x):
    y = skate.apply(net, x).reshape(-1, len(AT), 4)
    v = skate.apply(net, x * FLIP).reshape(y.shape) * SIGN
    q = (y + v) * 0.5
    q[..., 2:] /= np.maximum(length(q[..., 2:])[..., None], 1e-05)
    return q
