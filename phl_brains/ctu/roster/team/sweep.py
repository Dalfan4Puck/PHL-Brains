from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.giving as giving


def legal(grip, initial):
    grip = np.clip(grip, *giving.LIMITS).astype("f")
    grip[..., 0] = np.rint(grip[..., 0])
    previous = initial
    step = np.array([2.0, 12.0, 17.0], "f")
    for frame in range(grip.shape[1]):
        grip[:, frame] = np.clip(grip[:, frame], previous - step, previous + step)
        previous = grip[:, frame]
    return grip


def options(obs, grip, library, exclude=-1):
    weight = np.array(
        [
            1,
            1,
            0.65,
            0.04,
            0.08,
            0.22,
            0.18,
            2.7,
            2.7,
            0.4,
            0.42,
            0.42,
            0.24,
            3.0,
            3.0,
            0.5,
            1.0,
            1.0,
            0.5,
            0.26,
            0.54,
            2.1,
        ],
        "f",
    )
    d = ((library["context"] - obs) ** 2 * weight).sum(-1)
    d[library["group"] == exclude] = np.inf
    ids = np.argsort(d, kind="stable")[:26]
    hh = library["grip"][ids]
    prev = library["origin"][ids]
    t = np.arange(1, 13, dtype="f")[None, :, None]
    template = hh + (grip - prev)[:, None, :] * np.exp(-t / 5)
    relative = grip + (hh - prev[:, None, :]) * 0.93
    taper = np.array([0.16, 0.4, 0.75, 0.94, 1.0, 1.0, 1.0, 1.0, 0.93, 0.87, 0.81, 0.76], "f")
    deltas = np.array(
        [(w, p, y) for w in (-1, 0, 1) for p in (-14, -6, 1, 8) for y in (-27, -12, 0, 12, 27)], "f"
    )
    initial = np.broadcast_to(grip, (1, 12, 3))
    ramp = deltas[:, None, :] * taper[None, :, None]
    centre = template[:4].mean(0, keepdims=True)
    hands = np.concatenate((initial, template, relative, initial + ramp, centre + ramp * 0.78), axis=0)
    return legal(hands, grip)


def reverse_hands(u, b):
    physical = u.copy()
    physical[..., [0, 5, 7]] *= b[1]
    return physical
